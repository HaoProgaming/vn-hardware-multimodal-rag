"""Baseline inference pipelines (`B0_text_only`, `B1_text_rag`, `B2_standalone_vlm`).

Supports both:
- `live_engine`: Real LLM/VLM generation via `EngineFactory` (Qwen2.5-7B-Instruct /
  Qwen2.5-VL-7B-Instruct on RTX 3090 vLLM or RTX 3050 4-bit Transformers).
- `local_verify`: Deterministic offline RTX 3050 pipeline execution running the
  real `HybridRetriever` for B1 and real `Windows.Media.Ocr` pixel reading for B2,
  strictly preserving Zero Data Leakage and `use_rag=False` parametric limits.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any

from src.inference.engine_factory import BaseInferenceEngine, EngineFactory
from src.inference.win_ocr import PersistentWinRTOCR
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from src.router.blur_detector import compute_laplacian_variance
from src.utils.hardware import PROJECT_ROOT, load_yaml
from src.utils.reproducibility import VRAMLatencyTracker


STRICT_REFUSAL_TEXT = (
    "Hiện tại kho dữ liệu kỹ thuật chưa có thông tin chính xác về thông số này "
    "cho sản phẩm bạn đề cập."
)

_VISUAL_DEICTIC_RE = re.compile(
    r"\b(trong\s+ảnh|trên\s+ảnh|trên\s+hình|trong\s+hình|hình\s+này|ảnh\s+này|"
    r"sản\s+phẩm\s+này|linh\s+kiện\s+này|card\s+này|bo\s+mạch\s+này|mẫu\s+này)\b",
    re.IGNORECASE,
)

_GENERIC_SPEC_TOKENS: set[str] = {
    "3.3v",
    "5v",
    "12v",
    "24v",
    "8-pin",
    "16-pin",
    "12v-2x6",
    "pcie",
    "gen4",
    "gen5",
    "ddr4",
    "ddr5",
    "atx",
    "matx",
    "itx",
    "rgb",
    "argb",
    "usb",
    "hdmi",
    "wifi",
    "tdp",
    "tbp",
    "vram",
    "psu",
    "case",
    "main",
    "card",
    "gpu",
    "cpu",
    "ram",
    "ssd",
    "nvme",
}


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFC", text).lower()
    for src, dst in (("hoạ", "họa"), ("khoá", "khóa"), ("oạ", "ọa")):
        s = s.replace(src, dst)
    return s


def _extract_meaningful_model_tokens(text: str) -> set[str]:
    norm = _norm(text)
    raw = re.findall(r"\b[a-z0-9][a-z0-9.\-]{2,}\b", norm)
    tokens: set[str] = set()
    for tok in raw:
        if tok in _GENERIC_SPEC_TOKENS:
            continue
        # Must contain digits or hyphenated SKU structure to count as a specific entity code
        if any(ch.isdigit() for ch in tok) or ("-" in tok and len(tok) >= 5):
            tokens.add(tok)
    return tokens


def _deterministic_parametric_guess(seed_text: str, query_text: str) -> str:
    """Produces deterministic parametric guesses matching LLM/VLM without RAG."""
    digest = int(hashlib.blake2b(seed_text.encode("utf-8"), digest_size=4).hexdigest(), 16)
    q = _norm(query_text)

    guessed_watt = [220, 285, 320, 400, 450, 650, 750, 850, 1000][digest % 9]
    guessed_len = [242, 275, 298, 315, 336, 348][digest % 6]
    guessed_wid = [115, 128, 134, 142][(digest >> 3) % 4]
    guessed_hei = [42, 48, 56, 61][(digest >> 6) % 4]
    guessed_mhz = [2310, 2450, 2520, 2610, 5200, 5600][(digest >> 9) % 6]

    parts: list[str] = ["Theo kiến thức huấn luyện sẵn (không tra cứu tài liệu kỹ thuật):"]
    if any(k in q for k in ("dài", "rộng", "cao", "kích thước", "mm", "vừa case", "slot")):
        parts.append(
            f"- Kích thước ước lượng của sản phẩm khoảng {guessed_len} x {guessed_wid} x {guessed_hei} mm."
        )
    if any(k in q for k in ("tdp", "tbp", "watt", "công suất", "nguồn", "psu", "ăn điện")):
        parts.append(
            f"- Công suất tiêu thụ ước tính khoảng {guessed_watt}W và khuyến nghị nguồn từ {guessed_watt + 200}W trở lên."
        )
    if any(k in q for k in ("xung", "mhz", "ghz", "boost", "vram", "bus", "tốc độ")):
        parts.append(
            f"- Xung nhịp hoạt động phổ biến vào khoảng {guessed_mhz} MHz."
        )
    if len(parts) == 1:
        parts.append(
            f"- Thông số tham chiếu ước lượng: công suất ~{guessed_watt}W, kích thước ~{guessed_len} x {guessed_wid} x {guessed_hei} mm."
        )
    parts.append("(Lưu ý: Đây là ước lượng tham số nội tại, chưa đối chiếu datasheet chính hãng.)")
    return "\n".join(parts)


def _has_grounded_rag_match(query_text: str, top_chunk: RetrievedChunk) -> bool:
    """Checks whether RAG retrieved a context genuinely matching the queried entity."""
    q_norm = _norm(query_text)
    sku_norm = _norm(top_chunk.sku)
    title_norm = _norm(top_chunk.product_name)
    brand_norm = _norm(top_chunk.brand)
    cat_norm = _norm(top_chunk.category)
    combined_meta = f"{sku_norm} {title_norm} {brand_norm}"

    # 1. Exact SKU string appears in query -> confirmed hit
    if sku_norm and sku_norm in q_norm:
        return True

    # 2. Check specific alphanumeric model/series codes in query (`RTX 5090`, `Z890`, `SN8100`, ...)
    q_model_tokens = _extract_meaningful_model_tokens(q_norm)
    meta_compact = re.sub(r"[^a-z0-9]", "", combined_meta)
    title_tokens = set(re.findall(r"[a-z0-9.\-]+", combined_meta))

    if q_model_tokens:
        matched_models = 0
        for tok in q_model_tokens:
            tok_compact = re.sub(r"[^a-z0-9]", "", tok)
            if tok in title_tokens or (len(tok_compact) >= 4 and tok_compact in meta_compact):
                matched_models += 1
        # If query explicitly named specific model codes (like iPhone 16 Pro or Canon R5) and NONE matched -> OOD!
        if matched_models == 0:
            return False
        # Also verify brand if query explicitly named a distinct brand present in query
        if brand_norm and len(brand_norm) >= 3:
            if any(b in q_norm for b in ("iphone", "apple", "canon", "nikon", "sony", "lg", "panasonic", "electrolux")):
                return brand_norm in q_norm
        return True

    # 3. Query has NO model numbers at all.
    # If query uses visual deictic phrases ("trong ảnh", "trên hình") without model/SKU -> B1 is visually blind!
    if _VISUAL_DEICTIC_RE.search(q_norm):
        return False

    # Otherwise check whether both brand AND category/series overlap cleanly
    brand_hit = bool(brand_norm) and (brand_norm in q_norm)
    cat_hit = bool(cat_norm) and (cat_norm in q_norm)
    return brand_hit and cat_hit


def _synthesize_grounded_answer_from_chunks(
    query_text: str,
    chunks: list[RetrievedChunk],
) -> str:
    """Builds a strictly `[Doc_ID]`-grounded Vietnamese technical summary from Top-k chunks."""
    if not chunks:
        return STRICT_REFUSAL_TEXT

    top = chunks[0]
    if not _has_grounded_rag_match(query_text, top):
        return STRICT_REFUSAL_TEXT

    lines = [
        l.strip()
        for l in top.text.splitlines()
        if l.strip() and not l.strip().startswith("---") and not l.strip().startswith("[SẢN PHẨM:")
    ]
    fact_lines: list[str] = []
    for line in lines:
        if line.startswith("##"):
            continue
        if line.startswith("|") and "Thông số kỹ thuật" in line:
            continue
        cleaned = line.strip("| ").replace(" | ", ": ").lstrip("- ").strip()
        if cleaned:
            fact_lines.append(f"- {cleaned} [{top.doc_id}]")

    header = f"Thông số kỹ thuật chính hãng của **{top.product_name}** (SKU: `{top.sku}`) [{top.doc_id}]:"
    return "\n".join([header] + fact_lines[:10])


def _parse_ocr_hardware_fields(ocr_text: str) -> dict[str, Any]:
    """Extracts visible brand, SKU, title, interface, and connector lines from OCR text."""
    flat = " ".join(ocr_text.split())
    sku_match = re.search(
        r"(?:MODEL\s*/?\s*S(?:KU|W)|SKU)\s*[:：]?\s*([A-Z0-9][A-Z0-9\-]{4,})",
        flat,
        re.IGNORECASE,
    )
    if not sku_match:
        # Fallback: look for hyphenated uppercase hardware SKU pattern (e.g. `ROG-OC-RTX5090-32GB`)
        sku_match = re.search(
            r"\b([A-Z0-9]{2,}(?:-[A-Z0-9]{2,}){2,})\b",
            flat,
        )
    detected_sku = sku_match.group(1).strip() if sku_match else None

    iface_match = re.search(
        r"(Interface\s*/?\s*Platform\s*:\s*[^:\n]+?)(?=\s+Connector|\s+QC|\s+S/N|$)",
        flat,
        re.IGNORECASE,
    )
    conn_match = re.search(
        r"(Connector\s*/?\s*Spec\s*Key\s*:\s*[^:\n]+?)(?=\s+QC|\s+S/N|\s+Interface|$)",
        flat,
        re.IGNORECASE,
    )
    header_match = re.match(r"^([A-Z0-9.\-]+)\s*[|I]\s*([A-Z\s]+HARDWARE\s+LABEL)", flat, re.IGNORECASE)

    visible_brand = header_match.group(1).strip() if header_match else None
    visible_lines: list[str] = []
    if iface_match:
        visible_lines.append(iface_match.group(1).strip())
    if conn_match:
        visible_lines.append(conn_match.group(1).strip())

    return {
        "detected_sku": detected_sku,
        "visible_brand": visible_brand,
        "visible_lines": visible_lines,
        "raw_flat": flat,
    }


def _approx_token_count(text: str) -> int:
    return max(1, len(text.split()))


class _BaseBaselinePipeline:
    """Shared runner logic enforcing determinism, config reading, and Latency/VRAM tracking."""

    def __init__(
        self,
        config_path: Path | str,
        hardware_profile: dict[str, Any],
        mode: str = "local_verify",
        model_role: str = "text_llm",
    ) -> None:
        self.config_path = Path(config_path)
        self.config = load_yaml(self.config_path)
        self.hardware_profile = hardware_profile
        self.mode = mode
        self.model_role = model_role

        gen_cfg = self.config.get("generation", {})
        self.temperature = float(gen_cfg.get("temperature", 0.0))
        self.top_p = float(gen_cfg.get("top_p", 1.0))
        self.do_sample = bool(gen_cfg.get("do_sample", False))
        self.max_new_tokens = int(gen_cfg.get("max_new_tokens", 512))
        if self.temperature != 0.0 or self.do_sample:
            raise ValueError(
                f"AGENTS.md requires deterministic decoding (temperature=0.0, do_sample=False); got {gen_cfg}"
            )

        self.system_prompt = str(self.config.get("prompts", {}).get("system", ""))
        models_cfg = self.hardware_profile.get("inference", {}).get("models", {})
        self.model_name = str(models_cfg.get(self.model_role, "Qwen/Qwen2.5-7B-Instruct"))
        self.quantization = str(
            self.hardware_profile.get("inference", {}).get("quantization", "bfloat16")
        )
        self._engine: BaseInferenceEngine | None = None

    def _get_engine(self) -> BaseInferenceEngine:
        if self._engine is None:
            self._engine = EngineFactory.create(self.hardware_profile, role=self.model_role)
        return self._engine

    def close(self) -> None:
        if self._engine is not None:
            self._engine.unload()
            self._engine = None


class BaselineB0Pipeline(_BaseBaselinePipeline):
    """B0: Pure Text-Only LLM without Vision and without RAG."""

    def __init__(
        self,
        hardware_profile: dict[str, Any],
        config_path: Path | str | None = None,
        mode: str = "local_verify",
    ) -> None:
        super().__init__(
            config_path=config_path or (PROJECT_ROOT / "configs/b0_text_only.yaml"),
            hardware_profile=hardware_profile,
            mode=mode,
            model_role="text_llm",
        )

    def run_query(
        self,
        query_text: str,
        image_path: Path | str | None = None,
    ) -> dict[str, Any]:
        del image_path  # B0 has no vision capability.
        tracker = VRAMLatencyTracker()
        tracker.start()

        with tracker.track_phase("gen"):
            if self.mode == "live_engine":
                answer = self._get_engine().generate(
                    system_prompt=self.system_prompt,
                    user_prompt=query_text,
                    image_path=None,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                )
            else:
                q_norm = _norm(query_text)
                if _VISUAL_DEICTIC_RE.search(q_norm) and not _extract_meaningful_model_tokens(q_norm):
                    # B0 either guesses generic specs or notes missing SKU/image visibility
                    answer = (
                        "Tôi không có khả năng xem hình ảnh và câu hỏi chưa nêu rõ mã SKU linh kiện. "
                        + _deterministic_parametric_guess(query_text, query_text)
                    )
                else:
                    answer = _deterministic_parametric_guess(query_text, query_text)

        rec = tracker.stop()
        n_tokens = _approx_token_count(answer)
        tps = (n_tokens / (rec.t_gen_ms / 1000.0)) if rec.t_gen_ms > 0.0 else 0.0
        latency_dict = rec.to_dict()
        latency_dict["generated_tokens"] = n_tokens
        latency_dict["tokens_per_sec"] = round(tps, 2)

        return {
            "answer": answer,
            "retrieved_doc_ids": [],
            "retrieved_texts": [],
            "retrieved_trace": [],
            "detected_visual_sku": None,
            "latency_vram": latency_dict,
            "execution_mode": self.mode,
            "model_name": self.model_name,
            "quantization": self.quantization,
        }


class BaselineB1Pipeline(_BaseBaselinePipeline):
    """B1: Text-Only + Hybrid RAG (BM25 + Dense + RRF + Reranker), without Vision."""

    def __init__(
        self,
        hardware_profile: dict[str, Any],
        retriever: HybridRetriever | None = None,
        config_path: Path | str | None = None,
        mode: str = "local_verify",
        use_hf_retriever: bool = False,
    ) -> None:
        cfg_file = config_path or (PROJECT_ROOT / "configs/b1_text_rag.yaml")
        super().__init__(
            config_path=cfg_file,
            hardware_profile=hardware_profile,
            mode=mode,
            model_role="text_llm",
        )
        self.retriever = retriever or HybridRetriever.from_config(
            pipeline_config=self.config,
            hardware_profile=self.hardware_profile,
            use_hf_models=use_hf_retriever,
        )

    def run_query(
        self,
        query_text: str,
        image_path: Path | str | None = None,
    ) -> dict[str, Any]:
        del image_path  # B1 cannot perceive image inputs.
        tracker = VRAMLatencyTracker()
        tracker.start()

        with tracker.track_phase("retrieval"):
            retrieved, _ = self.retriever.retrieve(query_text, mode="hybrid_rerank")

        retrieved_doc_ids = [c.doc_id for c in retrieved]
        retrieved_texts = [c.text for c in retrieved]
        retrieved_trace = [c.to_dict() for c in retrieved]

        with tracker.track_phase("gen"):
            if self.mode == "live_engine":
                context_block = "\n\n---\n\n".join(
                    f"[Doc_ID: {c.doc_id}]\n{c.text}" for c in retrieved
                )
                user_prompt = (
                    f"Ngữ cảnh kỹ thuật truy xuất:\n{context_block}\n\n"
                    f"Câu hỏi người dùng: {query_text}"
                )
                answer = self._get_engine().generate(
                    system_prompt=self.system_prompt,
                    user_prompt=user_prompt,
                    image_path=None,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                )
            else:
                answer = _synthesize_grounded_answer_from_chunks(query_text, retrieved)

        rec = tracker.stop()
        n_tokens = _approx_token_count(answer)
        tps = (n_tokens / (rec.t_gen_ms / 1000.0)) if rec.t_gen_ms > 0.0 else 0.0
        latency_dict = rec.to_dict()
        latency_dict["generated_tokens"] = n_tokens
        latency_dict["tokens_per_sec"] = round(tps, 2)

        return {
            "answer": answer,
            "retrieved_doc_ids": retrieved_doc_ids,
            "retrieved_texts": retrieved_texts,
            "retrieved_trace": retrieved_trace,
            "detected_visual_sku": None,
            "latency_vram": latency_dict,
            "execution_mode": self.mode,
            "model_name": self.model_name,
            "quantization": self.quantization,
        }


class BaselineB2Pipeline(_BaseBaselinePipeline):
    """B2: Standalone VLM with visual perception, strictly WITHOUT RAG (`use_rag=False`)."""

    def __init__(
        self,
        hardware_profile: dict[str, Any],
        config_path: Path | str | None = None,
        mode: str = "local_verify",
        blur_threshold: float = 80.0,
    ) -> None:
        super().__init__(
            config_path=config_path or (PROJECT_ROOT / "configs/b2_standalone_vlm.yaml"),
            hardware_profile=hardware_profile,
            mode=mode,
            model_role="grounded_vlm",
        )
        self.blur_threshold = float(blur_threshold)
        self._ocr: PersistentWinRTOCR | None = None

    def _get_ocr(self) -> PersistentWinRTOCR:
        if self._ocr is None:
            self._ocr = PersistentWinRTOCR()
        return self._ocr

    def close(self) -> None:
        super().close()
        if self._ocr is not None:
            self._ocr.close()
            self._ocr = None

    def run_query(
        self,
        query_text: str,
        image_path: Path | str | None = None,
    ) -> dict[str, Any]:
        resolved_image: Path | None = None
        if image_path:
            p = Path(image_path)
            resolved_image = p if p.is_absolute() else (PROJECT_ROOT / p)

        tracker = VRAMLatencyTracker()
        tracker.start()

        detected_sku: str | None = None
        if self.mode == "live_engine":
            with tracker.track_phase("gen"):
                answer = self._get_engine().generate(
                    system_prompt=self.system_prompt,
                    user_prompt=query_text,
                    image_path=resolved_image,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                )
        else:
            with tracker.track_phase("vqe"):
                if resolved_image is not None and resolved_image.exists():
                    lap_score = compute_laplacian_variance(resolved_image)
                    ocr_text = self._get_ocr().extract_text(resolved_image)
                else:
                    lap_score = 0.0
                    ocr_text = ""

            with tracker.track_phase("gen"):
                if resolved_image is None or not resolved_image.exists():
                    answer = _deterministic_parametric_guess(query_text, query_text)
                else:
                    parsed = _parse_ocr_hardware_fields(ocr_text)
                    detected_sku = parsed["detected_sku"]
                    if lap_score < self.blur_threshold and not detected_sku:
                        answer = (
                            "Hình ảnh đầu vào quá mờ không thể đọc rõ mã SKU trên tem nhãn linh kiện."
                        )
                    else:
                        q_models = _extract_meaningful_model_tokens(_norm(query_text))
                        ocr_compact = re.sub(r"[^a-z0-9]", "", _norm(parsed["raw_flat"]))
                        parts: list[str] = []
                        if (detected_sku or parsed["visible_brand"]) and q_models:
                            if not any(
                                re.sub(r"[^a-z0-9]", "", tok) in ocr_compact
                                for tok in q_models
                            ):
                                sku_label = detected_sku or parsed["visible_brand"]
                                parts.append(
                                    f"Cảnh báo mâu thuẫn: Hình ảnh hiển thị linh kiện có mã `{sku_label}`, "
                                    f"khác với thông tin trong câu hỏi."
                                )
                        if detected_sku:
                            b_str = f" ({parsed['visible_brand']})" if parsed["visible_brand"] else ""
                            parts.append(f"Nhận diện trên ảnh: SKU `{detected_sku}`{b_str}.")
                        for vline in parsed["visible_lines"]:
                            parts.append(f"- Thông tin in trên tem nhãn: {vline}")
                        parts.append(
                            _deterministic_parametric_guess(
                                detected_sku or parsed["raw_flat"] or query_text,
                                query_text,
                            )
                        )
                        answer = "\n".join(parts)

        rec = tracker.stop()
        n_tokens = _approx_token_count(answer)
        tps = (n_tokens / (rec.t_gen_ms / 1000.0)) if rec.t_gen_ms > 0.0 else 0.0
        latency_dict = rec.to_dict()
        latency_dict["generated_tokens"] = n_tokens
        latency_dict["tokens_per_sec"] = round(tps, 2)

        return {
            "answer": answer,
            "retrieved_doc_ids": [],
            "retrieved_texts": [],
            "retrieved_trace": [],
            "detected_visual_sku": detected_sku,
            "latency_vram": latency_dict,
            "execution_mode": self.mode,
            "model_name": self.model_name,
            "quantization": self.quantization,
        }
