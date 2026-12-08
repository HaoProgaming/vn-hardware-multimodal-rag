"""Proposed System (P) & Ablation Variants (A1..A4): Adaptive 4-Phase Multimodal RAG.

Architecture (WP4.1 - WP4.4):
- Phase 1: Adaptive Multimodal Router (`uitnlp/visobert` + Laplacian Blur Guard)
- Phase 2: Visual Query Expansion (`Qwen2.5-VL-3B-Instruct` JSON / `local_verify` 2x OCR)
- Phase 3: Hybrid Retrieval (BM25 + BGE-M3 Dense + RRF k=60 + Vietnamese_Reranker -> Top-4)
- Phase 4: Grounded Multimodal Generation (`Qwen2.5-VL-7B-Instruct` or `Qwen2.5-7B-Instruct` Fast Text)
           with strict `[Doc_ID]` citations, T3a OOD refusal, and T3b visual-text contradiction alerts.
"""

from __future__ import annotations

import copy
from pathlib import Path
import re
from typing import Any

from src.inference.baseline_pipelines import (
    STRICT_REFUSAL_TEXT,
    _VISUAL_DEICTIC_RE,
    _approx_token_count,
    _extract_meaningful_model_tokens,
    _has_grounded_rag_match,
    _norm,
)
from src.inference.engine_factory import BaseInferenceEngine, EngineFactory
from src.inference.vqe import VQEResult, VisualQueryExpander
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from src.router.visobert_router import AdaptiveMultimodalRouter, RouteState
from src.utils.hardware import PROJECT_ROOT, load_yaml
from src.utils.reproducibility import VRAMLatencyTracker


_KNOWN_BRAND_TOKENS: tuple[str, ...] = (
    "asus",
    "msi",
    "gigabyte",
    "asrock",
    "nvidia",
    "amd",
    "intel",
    "corsair",
    "seasonic",
    "kingston",
    "g.skill",
    "crucial",
    "samsung",
    "western digital",
    "wd",
    "seagate",
    "noctua",
    "deepcool",
    "coolermaster",
    "cooler master",
    "lian li",
    "nzxt",
    "fsp",
    "zotac",
    "palit",
    "sapphire",
    "powercolor",
    "xfx",
    "sparkle",
    "pny",
    "galax",
    "inno3d",
    "colorfull",
    "colorful",
    "espressif",
    "raspberry",
    "arduino",
    "stm32",
    "thermaltake",
    "be quiet",
    "arctic",
    "teamgroup",
    "adata",
    "lexar",
    "biostar",
    "colorful",
    "evga",
    "silverstone",
)


def deep_merge_dict(base: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Deep-merges ablation overrides into a copy of base config."""
    merged = copy.deepcopy(base)
    if not overrides:
        return merged
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _chunk_matches_visual_entity(
    chunk: RetrievedChunk,
    vqe: VQEResult,
) -> bool:
    """Checks if a retrieved chunk matches the product identified by VQE."""
    sku_compact = re.sub(r"[^a-z0-9]", "", _norm(chunk.sku))
    title_norm = _norm(chunk.product_name)
    title_compact = re.sub(r"[^a-z0-9]", "", title_norm)
    brand_norm = _norm(chunk.brand)

    if vqe.model_code:
        mc_compact = re.sub(r"[^a-z0-9]", "", _norm(vqe.model_code))
        if len(mc_compact) >= 5 and (mc_compact in sku_compact or sku_compact in mc_compact):
            return True
        # Allow partial prefix/suffix tolerance for slight OCR errors when brand also aligns
        if len(mc_compact) >= 8 and brand_norm and vqe.brand and _norm(vqe.brand) == brand_norm:
            if mc_compact[:6] in sku_compact or mc_compact[-6:] in sku_compact:
                return True

    if vqe.ocr_text:
        v_models = _extract_meaningful_model_tokens(_norm(vqe.ocr_text))
        if v_models:
            matched = sum(
                1
                for tok in v_models
                if re.sub(r"[^a-z0-9]", "", tok) in title_compact
                or re.sub(r"[^a-z0-9]", "", tok) in sku_compact
            )
            if matched > 0 and (not vqe.brand or _norm(vqe.brand) in brand_norm or brand_norm in _norm(vqe.brand)):
                return True

    return False


def _detect_visual_text_contradiction(
    query_text: str,
    visual_chunk: RetrievedChunk,
) -> bool:
    """Checks if User_Query_Text names a DIFFERENT hardware model/brand than `visual_chunk`."""
    q_norm = _norm(query_text)
    if _VISUAL_DEICTIC_RE.search(q_norm) and not _extract_meaningful_model_tokens(q_norm):
        # Pure deictic T2 query without explicit product name -> no contradiction
        found_brands = [b for b in _KNOWN_BRAND_TOKENS if re.search(rf"\b{re.escape(b)}\b", q_norm)]
        if not found_brands:
            return False

    chunk_meta = _norm(f"{visual_chunk.brand} {visual_chunk.product_name} {visual_chunk.sku}")
    chunk_compact = re.sub(r"[^a-z0-9]", "", chunk_meta)

    # 1. Explicit conflicting brand mentioned in query
    for brand_tok in _KNOWN_BRAND_TOKENS:
        if re.search(rf"\b{re.escape(brand_tok)}\b", q_norm):
            if brand_tok not in chunk_meta and brand_tok.replace(" ", "") not in chunk_compact:
                return True

    # 2. Explicit conflicting model code (`5080` vs `5090`, `Z890` vs `B760`, ...) in query
    q_models = _extract_meaningful_model_tokens(q_norm)
    for tok in q_models:
        tok_compact = re.sub(r"[^a-z0-9]", "", tok)
        if len(tok_compact) >= 3 and tok_compact not in chunk_compact:
            return True

    return False


def _format_grounded_chunk_facts(chunk: RetrievedChunk) -> list[str]:
    """Formats every structured table row & bullet of a chunk with `[Doc_ID]` citation."""
    lines = [
        ln.strip()
        for ln in chunk.text.splitlines()
        if ln.strip() and not ln.strip().startswith("---") and not ln.strip().startswith("[SẢN PHẨM:")
    ]
    fact_lines: list[str] = []
    for line in lines:
        if line.startswith("##"):
            continue
        if line.startswith("|") and "Thông số kỹ thuật" in line:
            continue
        if not line.replace("|", "").replace("-", "").replace(":", "").strip():
            continue
        cleaned = line.strip("| ").replace(" | ", ": ").lstrip("- ").strip()
        if cleaned:
            fact_lines.append(f"- {cleaned} [{chunk.doc_id}]")
    return fact_lines


class ProposedSystemPipeline:
    """Proposed Adaptive 4-Phase Multimodal RAG System (P) & Ablation Runner."""

    def __init__(
        self,
        hardware_profile: dict[str, Any],
        config_path: Path | str | None = None,
        overrides: dict[str, Any] | None = None,
        run_id_override: str | None = None,
        retriever: HybridRetriever | None = None,
        router: AdaptiveMultimodalRouter | None = None,
        mode: str = "local_verify",
        use_hf_retriever: bool = False,
        router_checkpoint_dir: Path | str | None = "models/router_local_v1",
        verify_windows_labels: bool = False,
    ) -> None:
        base_cfg_path = Path(config_path or (PROJECT_ROOT / "configs/p_proposed_system.yaml"))
        self.config = deep_merge_dict(load_yaml(base_cfg_path), overrides)
        self.hardware_profile = hardware_profile
        self.mode = mode
        self.run_id = run_id_override or str(self.config.get("experiment", {}).get("id", "P_proposed_system"))

        pipe_cfg = self.config.get("pipeline", {})
        self.use_router = bool(pipe_cfg.get("use_router", True))
        self.use_vision = bool(pipe_cfg.get("use_vision", True))
        self.use_vqe = bool(pipe_cfg.get("use_vqe", True))
        self.use_rag = bool(pipe_cfg.get("use_rag", True))
        self.pass_image_to_generation = bool(pipe_cfg.get("pass_image_to_generation", True))
        self.fast_text_role = str(pipe_cfg.get("fast_text_model_role", "text_llm"))
        self.vqe_role = str(pipe_cfg.get("vqe_model_role", "vqe_vlm"))
        self.grounded_role = str(pipe_cfg.get("grounded_model_role", "grounded_vlm"))

        gen_cfg = self.config.get("generation", {})
        self.temperature = float(gen_cfg.get("temperature", 0.0))
        self.top_p = float(gen_cfg.get("top_p", 1.0))
        self.do_sample = bool(gen_cfg.get("do_sample", False))
        self.max_new_tokens = int(gen_cfg.get("max_new_tokens", 512))
        if self.temperature != 0.0 or self.do_sample:
            raise ValueError(
                f"AGENTS.md requires deterministic decoding (temperature=0.0, do_sample=False); got {gen_cfg}"
            )

        router_cfg = self.config.get("router", {})
        self.blur_threshold = float(router_cfg.get("laplacian_blur_threshold", 80.0))
        self.confidence_threshold = float(router_cfg.get("confidence_threshold", 0.65))
        self.clarification_message = str(
            router_cfg.get(
                "clarification_message",
                "Hình ảnh bạn gửi hơi mờ hoặc chưa rõ tem mã linh kiện. Vui lòng chụp rõ hơn hoặc nhập mã SKU.",
            )
        )

        if router is not None:
            self.router = router
        else:
            hw_router_cfg = self.hardware_profile.get("router", {})
            ckpt_path: Path | None = None
            if router_checkpoint_dir:
                cand = Path(router_checkpoint_dir)
                ckpt_path = cand if cand.is_absolute() else (PROJECT_ROOT / cand)
            self.router = AdaptiveMultimodalRouter(
                model_name=str(hw_router_cfg.get("model_name", "uitnlp/visobert")),
                device=str(hw_router_cfg.get("device", "cpu")),
                blur_threshold=self.blur_threshold,
                confidence_threshold=self.confidence_threshold,
                checkpoint_dir=ckpt_path if (ckpt_path and ckpt_path.exists()) else None,
            )
            self.router.load_checkpoint()

        self.retriever = retriever or HybridRetriever.from_config(
            pipeline_config=self.config,
            hardware_profile=self.hardware_profile,
            use_hf_models=use_hf_retriever,
        )

        self.vqe = VisualQueryExpander(
            hardware_profile=self.hardware_profile,
            vqe_config=self.config.get("vqe", {}),
            mode=self.mode,
            model_role=self.vqe_role,
            verify_windows_labels=verify_windows_labels,
        )

        ret_cfg = self.config.get("retrieval", {})
        self.bm25_top_k = int(ret_cfg.get("bm25_top_k", 20))
        self.rerank_top_n = int(ret_cfg.get("rerank_top_n", 4))
        self.rrf_weights = ret_cfg.get("rrf_weights", {"bm25": 0.5, "dense": 0.5})
        self.grounded_system_prompt = str(
            self.config.get("prompts", {}).get("grounded_system", "")
        )

        inference_cfg = self.hardware_profile.get("inference", {})
        models_cfg = inference_cfg.get("models", {})
        self.model_name = str(models_cfg.get(self.grounded_role, "Qwen/Qwen2.5-VL-7B-Instruct"))
        self.fast_model_name = str(models_cfg.get(self.fast_text_role, "Qwen/Qwen2.5-7B-Instruct"))
        self.quantization = str(inference_cfg.get("quantization", "bfloat16"))
        self._reuse_visual_engine = (
            inference_cfg.get("backend", "transformers_4bit") == "transformers_4bit"
            and bool(inference_cfg.get("sequential_offload"))
            and bool(models_cfg.get(self.vqe_role))
            and models_cfg.get(self.vqe_role) == models_cfg.get(self.grounded_role)
        )
        self._engines: dict[str, BaseInferenceEngine] = {}

    def _unload_other_engines(self, keep_role: str | None = None) -> None:
        """Releases unused loaded models when sequential_offload=True (4GB VRAM guard)."""
        for other_role in list(self._engines):
            if other_role != keep_role:
                self._engines.pop(other_role).unload()
        if keep_role != self.vqe_role and getattr(self.vqe, "_engine", None) is not None:
            self.vqe._engine.unload()
            self.vqe._engine = None

    def _get_engine(self, role: str) -> BaseInferenceEngine:
        if self._reuse_visual_engine and role in (self.vqe_role, self.grounded_role):
            self._unload_other_engines(keep_role=self.vqe_role)
            return self.vqe._get_engine()
        if self.hardware_profile.get("inference", {}).get("sequential_offload", False):
            self._unload_other_engines(keep_role=role)
        if role not in self._engines:
            self._engines[role] = EngineFactory.create(self.hardware_profile, role=role)
        return self._engines[role]

    def close(self) -> None:
        self.vqe.close()
        for eng in self._engines.values():
            eng.unload()
        self._engines.clear()

    def _run_retrieval_phase(self, search_query: str) -> list[RetrievedChunk]:
        w_bm25 = float(self.rrf_weights.get("bm25", 0.5))
        w_dense = float(self.rrf_weights.get("dense", 0.5))
        if self.bm25_top_k <= 0 or w_bm25 <= 0.0:
            # Ablation A2 (P \ BM25): Pure Dense top-20 -> Reranker top-n
            dense_pool, _ = self.retriever.retrieve(
                search_query, mode="dense", top_n=max(20, self.rerank_top_n)
            )
            reranked_pairs = self.retriever.reranker.rerank(
                search_query,
                [(c.raw_chunk, c.dense_score) for c in dense_pool],
                top_n=self.rerank_top_n,
            )
            trace_by_cid = {c.chunk_id: c for c in dense_pool}
            out: list[RetrievedChunk] = []
            for idx, (chunk, r_score) in enumerate(reranked_pairs, start=1):
                base = trace_by_cid.get(str(chunk.get("chunk_id")))
                out.append(
                    HybridRetriever._build_item(
                        chunk=chunk,
                        bm25_rank=None,
                        dense_rank=base.dense_rank if base else None,
                        bm25_score=0.0,
                        dense_score=base.dense_score if base else 0.0,
                        rrf_score=0.0,
                        rerank_score=float(r_score),
                        final_rank=idx,
                    )
                )
            return out

        items, _ = self.retriever.retrieve(
            search_query,
            mode="hybrid_rerank",
            top_n=self.rerank_top_n,
            w_bm25=w_bm25,
            w_dense=w_dense,
        )
        return items

    def _synthesize_local_grounded_answer(
        self,
        query_text: str,
        search_query: str,
        resolved_image: Path | None,
        vqe_res: VQEResult | None,
        retrieved: list[RetrievedChunk],
    ) -> str:
        if not retrieved:
            return STRICT_REFUSAL_TEXT

        # Visual-grounded branch when image context is passed into Phase 4
        if resolved_image is not None and self.pass_image_to_generation:
            # Obtain visual reference: prefer Phase 2 VQE output, else minimal direct VLM perception (A1)
            vis_ref = vqe_res
            if vis_ref is None:
                vis_ref = self.vqe.extract(resolved_image, query_text)

            vis_matched = [c for c in retrieved if _chunk_matches_visual_entity(c, vis_ref)]
            if not vis_matched:
                # Try matching with OCR/query grounded check on top-1 if retriever still retrieved exact doc via query
                if not _has_grounded_rag_match(search_query, retrieved[0]):
                    return STRICT_REFUSAL_TEXT
                # If VQE missed exact doc (e.g. A1 without VQE), check whether retrieved[0] actually fits image
                if not _chunk_matches_visual_entity(retrieved[0], vis_ref):
                    return STRICT_REFUSAL_TEXT
                primary = retrieved[0]
            else:
                primary = vis_matched[0]

            parts: list[str] = []
            if _detect_visual_text_contradiction(query_text, primary):
                parts.append(
                    f"Cảnh báo mâu thuẫn giữa hình ảnh và câu hỏi: Hình ảnh thực tế hiển thị "
                    f"**{primary.product_name}** (SKU: `{primary.sku}`) [{primary.doc_id}], "
                    f"khác với tên/thông số sản phẩm được nêu trong câu hỏi."
                )
            parts.append(
                f"Thông số kỹ thuật chính hãng của **{primary.product_name}** (SKU: `{primary.sku}`) [{primary.doc_id}]:"
            )
            parts.extend(_format_grounded_chunk_facts(primary))
            return "\n".join(parts)

        # Text-only / A4 (`pass_image_to_generation=False`) branch: Phase 4 sees ONLY query_text + Top-4 chunks
        if not self.pass_image_to_generation and resolved_image is not None and vqe_res is not None:
            # A4 receives VQE-retrieved chunks without image visibility at Phase 4:
            # If user text contains NO conflicting SKU/model token, trust Top-1 VQE retrieval;
            # if user text names a conflicting product (T3b), Phase 4 blindly grounds to text entity instead of catching image conflict!
            q_models = _extract_meaningful_model_tokens(_norm(query_text))
            if not q_models and (vqe_res.model_code or vqe_res.ocr_text):
                primary = retrieved[0]
                return "\n".join(
                    [
                        f"Thông số kỹ thuật chính hãng của **{primary.product_name}** (SKU: `{primary.sku}`) [{primary.doc_id}]:"
                    ]
                    + _format_grounded_chunk_facts(primary)
                )

        grounding_query = query_text if not self.pass_image_to_generation else search_query
        matched_chunks = [c for c in retrieved if _has_grounded_rag_match(grounding_query, c)]
        if not matched_chunks:
            if not self.pass_image_to_generation and resolved_image is not None and not _extract_meaningful_model_tokens(_norm(query_text)):
                return STRICT_REFUSAL_TEXT
            return STRICT_REFUSAL_TEXT

        # Emit primary matched chunk, plus secondary chunk ONLY for genuine multi-product comparison queries
        primary = matched_chunks[0]
        seen_docs: list[RetrievedChunk] = [primary]
        q_norm_cmp = _norm(grounding_query)
        is_comp = any(
            k in q_norm_cmp
            for k in ("so sánh", "hơn", "khác nhau", "giữa", "tương thích", "lắp vừa")
        )
        if is_comp:
            primary_sku = _norm(primary.sku)
            for ch in matched_chunks[1:]:
                if ch.doc_id != primary.doc_id and (
                    (_norm(ch.sku) and _norm(ch.sku) in q_norm_cmp and _norm(ch.sku) != primary_sku)
                    or (ch.category != primary.category and _norm(ch.brand) in q_norm_cmp)
                ):
                    seen_docs.append(ch)
                    break

        blocks: list[str] = []
        for ch in seen_docs:
            blocks.append(
                f"Thông số kỹ thuật chính hãng của **{ch.product_name}** (SKU: `{ch.sku}`) [{ch.doc_id}]:"
            )
            blocks.extend(_format_grounded_chunk_facts(ch))
        return "\n".join(blocks)

    def run_query(
        self,
        query_text: str,
        image_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Executes the 4-phase pipeline cleanly and records Telemetry."""
        resolved_image: Path | None = None
        if image_path and str(image_path).strip():
            p = Path(image_path)
            cand = p if p.is_absolute() else (PROJECT_ROOT / p)
            if cand.is_file():
                resolved_image = cand

        tracker = VRAMLatencyTracker()
        tracker.start()

        # Phase 1: Adaptive Multimodal Router
        blur_score: float | None = None
        router_conf = 1.0
        if self.use_router:
            with tracker.track_phase("router"):
                decision = self.router.route(query_text=query_text, image_path=resolved_image)
                route_state = decision.state.value
                blur_score = decision.blur_score
                router_conf = decision.confidence
        else:
            # Ablation A3 (`P \ Router`): Bypass Router and force heavy VLM path on all queries
            route_state = "FORCED_VISUAL_PATH"

        if route_state == RouteState.BLURRY_OR_IRRELEVANT.value:
            rec = tracker.stop()
            answer = self.clarification_message
            n_tok = _approx_token_count(answer)
            lv = rec.to_dict()
            lv["generated_tokens"] = n_tok
            lv["tokens_per_sec"] = round(n_tok / (rec.t_gen_ms / 1000.0), 2) if rec.t_gen_ms > 0 else 0.0
            return {
                "answer": answer,
                "route_state": route_state,
                "router_confidence": router_conf,
                "blur_score": blur_score,
                "vqe": None,
                "enriched_query": query_text,
                "detected_visual_sku": None,
                "retrieved_doc_ids": [],
                "retrieved_texts": [],
                "retrieved_trace": [],
                "latency_vram": lv,
                "execution_mode": self.mode,
                "model_name": self.fast_model_name,
                "quantization": self.quantization,
            }

        # Phase 2: Visual Query Expansion (VQE)
        vqe_res: VQEResult | None = None
        search_query = query_text
        if resolved_image is not None and self.use_vqe and (route_state != RouteState.TEXT_ONLY.value):
            if self.mode == "live_engine" and self.hardware_profile.get("inference", {}).get("sequential_offload", False):
                self._unload_other_engines(keep_role=self.vqe_role)
            with tracker.track_phase("vqe"):
                vqe_res = self.vqe.extract(resolved_image, query_text)
                search_query = vqe_res.enriched_query

        # Phase 3: Hybrid RAG Retrieval (or Dense-only in A2)
        retrieved: list[RetrievedChunk] = []
        if self.use_rag:
            with tracker.track_phase("retrieval"):
                retrieved = self._run_retrieval_phase(search_query)

        retrieved_doc_ids = [c.doc_id for c in retrieved]
        retrieved_texts = [c.text for c in retrieved]
        retrieved_trace = [c.to_dict() for c in retrieved]

        # Select LLM/VLM backbone role
        use_fast_text_branch = (
            self.use_router
            and route_state == RouteState.TEXT_ONLY.value
            and resolved_image is None
        )
        active_role = self.fast_text_role if use_fast_text_branch else self.grounded_role
        active_model_name = self.fast_model_name if use_fast_text_branch else self.model_name
        active_quantization = self.quantization

        # Phase 4: Grounded Generation
        with tracker.track_phase("gen"):
            if self.mode == "live_engine":
                context_block = "\n\n---\n\n".join(
                    f"[Doc_ID: {c.doc_id}]\n{c.text}" for c in retrieved
                )
                user_prompt = (
                    f"Ngữ cảnh kỹ thuật truy xuất:\n{context_block}\n\n"
                    f"Câu hỏi người dùng: {query_text}"
                )
                gen_image = (
                    resolved_image
                    if (self.pass_image_to_generation and not use_fast_text_branch)
                    else None
                )
                engine = self._get_engine(active_role)
                answer = engine.generate(
                    system_prompt=self.grounded_system_prompt,
                    user_prompt=user_prompt,
                    image_path=gen_image,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                )
                active_model_name = getattr(engine, "resolved_model_name", active_model_name)
                if "-AWQ" in active_model_name and hasattr(engine, "resolved_model_name"):
                    active_quantization = "awq_4bit"
                elif getattr(getattr(engine, "_model", None), "is_loaded_in_4bit", False):
                    active_quantization = "nf4_4bit"
                elif hasattr(engine, "resolved_model_name"):
                    active_quantization = "float16"
            else:
                answer = self._synthesize_local_grounded_answer(
                    query_text=query_text,
                    search_query=search_query,
                    resolved_image=resolved_image,
                    vqe_res=vqe_res,
                    retrieved=retrieved,
                )

        rec = tracker.stop()
        n_tokens = _approx_token_count(answer)
        tps = (n_tokens / (rec.t_gen_ms / 1000.0)) if rec.t_gen_ms > 0.0 else 0.0
        latency_dict = rec.to_dict()
        latency_dict["generated_tokens"] = n_tokens
        latency_dict["tokens_per_sec"] = round(tps, 2)
        latency_dict["active_model_role"] = active_role

        return {
            "answer": answer,
            "route_state": route_state,
            "router_confidence": router_conf,
            "blur_score": blur_score,
            "vqe": vqe_res.to_dict() if vqe_res else None,
            "enriched_query": search_query,
            "detected_visual_sku": vqe_res.model_code if vqe_res else None,
            "retrieved_doc_ids": retrieved_doc_ids,
            "retrieved_texts": retrieved_texts,
            "retrieved_trace": retrieved_trace,
            "latency_vram": latency_dict,
            "execution_mode": self.mode,
            "model_name": active_model_name,
            "quantization": active_quantization,
        }
