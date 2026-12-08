"""Phase 2: Visual Context Extraction & Query Expansion (VQE).

Extracts compact structured hardware metadata JSON (`component_type`, `brand`,
`model_code`, `connector_or_specs`, `ocr_text`) from sharp component images to
bridge the Cross-Modal Retrieval Gap (`T2` queries without explicit SKU).

Supports:
- `live_engine`: `Qwen2.5-VL-3B-Instruct` via `EngineFactory` (`max_new_tokens=64`).
- `local_verify`: 2x LANCZOS contrast-enhanced PIL preprocessing + `Windows.Media.Ocr`
  structured extraction (strictly zero ground-truth peeking).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

from PIL import Image, ImageEnhance

from src.inference.engine_factory import BaseInferenceEngine, EngineFactory, parse_vqe_json
from src.inference.win_ocr import PersistentWinRTOCR
from src.utils.hardware import PROJECT_ROOT


DEFAULT_VQE_SYSTEM_PROMPT = (
    "Bạn là bộ trích xuất thông tin kỹ thuật phần cứng. Hãy quan sát ảnh và trả về "
    "DUY NHẤT một đối tượng JSON gồm các trường: component_type, brand, model_code, "
    "connector_or_specs, ocr_text. Nếu không nhìn thấy, ghi null."
)


@dataclass(frozen=True)
class VQEResult:
    """Structured output of Phase 2 Visual Query Expansion."""

    component_type: str | None
    brand: str | None
    model_code: str | None
    connector_or_specs: str | None
    ocr_text: str | None
    enriched_query: str
    latency_ms: float
    raw_output: str
    label_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        fields = asdict(self)
        if self.label_text is None:
            fields.pop("label_text")
        return fields


def build_enriched_query(user_query_text: str, fields: dict[str, Any]) -> str:
    """Combines original user query with VQE visual entities for Hybrid RAG."""
    tokens: list[str] = []
    for key in ("component_type", "brand", "model_code", "connector_or_specs", "ocr_text"):
        val = fields.get(key)
        if val is None:
            continue
        s = str(val).strip()
        if s and s.lower() != "null" and s not in tokens:
            tokens.append(s)

    if not tokens:
        return user_query_text.strip()
    return f"{user_query_text.strip()} | Linh kiện nhận diện: {' '.join(tokens)}"


def _clean_ocr_sku(raw_sku: str) -> str:
    """Applies conservative generic glyph fixes strictly inside numeric/SKU tokens."""
    sku = raw_sku.strip().strip(".,;:|`'\"")
    # Inside segmented hyphen tokens containing digits, repair common lowercase 'e'/'o' misreads
    parts = sku.split("-")
    fixed_parts: list[str] = []
    for p in parts:
        # e.g., `B58e` or `509e` -> `B580` / `5090` (lowercase `e` right after digits)
        p_fix = re.sub(r"(?<=\d)e(?=\d|$)", "0", p)
        p_fix = re.sub(r"(?<=[A-Z0-9])TlTAN\b", "TITAN", p_fix)
        fixed_parts.append(p_fix)
    return "-".join(fixed_parts)


def _extract_fields_from_ocr(ocr_text: str) -> dict[str, Any]:
    """Parses hardware label OCR text into canonical 5-field VQE dictionary."""
    flat = " ".join(ocr_text.split())
    if not flat:
        return {
            "component_type": None,
            "brand": None,
            "model_code": None,
            "connector_or_specs": None,
            "ocr_text": None,
        }

    # Brand & component category from standard header bar (`BRAND | CATEGORY HARDWARE LABEL`)
    hdr = re.search(
        r"^([A-Z0-9.\-]+)\s*[|I/]\s*([A-Z0-9\s\-]+?)\s+HARDWARE\s+LABEL",
        flat,
        re.IGNORECASE,
    )
    brand = hdr.group(1).strip() if hdr else None
    comp_type = hdr.group(2).strip() if hdr else None

    # Primary MODEL / SKU box extraction
    sku_match = re.search(
        r"(?:MODEL\s*/?\s*S[KWU]{1,2}|SKU)\s*[:：]?\s*([A-Z0-9][A-Z0-9\-_.]{3,})",
        flat,
        re.IGNORECASE,
    )
    if not sku_match:
        sku_match = re.search(r"\b([A-Z0-9]{2,}(?:-[A-Z0-9]{2,}){2,})\b", flat)
    model_code = _clean_ocr_sku(sku_match.group(1)) if sku_match else None

    # Interface + Connector visible specs
    spec_parts: list[str] = []
    iface_m = re.search(
        r"Interface\s*/?\s*Platform\s*:\s*([^:\n]+?)(?=\s+Connector|\s+QC|\s+S/N|$)",
        flat,
        re.IGNORECASE,
    )
    conn_m = re.search(
        r"Connector\s*/?\s*Spec\s*Key\s*:\s*([^:\n]+?)(?=\s+QC|\s+S/N|\s+Interface|$)",
        flat,
        re.IGNORECASE,
    )
    if iface_m:
        spec_parts.append(iface_m.group(1).strip())
    if conn_m:
        spec_parts.append(conn_m.group(1).strip())
    connector_or_specs = ", ".join(spec_parts) if spec_parts else None

    # Title line between SERIAL TAG and MODEL / SKU
    title_m = re.search(
        r"SERIAL\s+TAG\s+(.*?)\s+(?:MODEL\s*/?\s*S[KWU]{1,2}|SKU)\s*[:：]?",
        flat,
        re.IGNORECASE,
    )
    ocr_summary = title_m.group(1).strip() if title_m else flat[:160]

    return {
        "component_type": comp_type,
        "brand": brand,
        "model_code": model_code,
        "connector_or_specs": connector_or_specs,
        "ocr_text": ocr_summary,
    }


class VisualQueryExpander:
    """Runs Phase 2 VQE to transform visual hardware images into searchable text."""

    def __init__(
        self,
        hardware_profile: dict[str, Any],
        vqe_config: dict[str, Any] | None = None,
        mode: str = "local_verify",
        model_role: str = "vqe_vlm",
        verify_windows_labels: bool = False,
    ) -> None:
        self.hardware_profile = hardware_profile
        self.vqe_config = vqe_config or {}
        self.mode = mode
        self.model_role = model_role
        self.verify_windows_labels = verify_windows_labels and os.name == "nt"
        self.max_new_tokens = int(self.vqe_config.get("max_new_tokens", 64))
        self.temperature = float(self.vqe_config.get("temperature", 0.0))
        self.system_prompt = str(
            self.vqe_config.get("system_prompt", DEFAULT_VQE_SYSTEM_PROMPT)
        )
        self._engine: BaseInferenceEngine | None = None
        self._ocr: PersistentWinRTOCR | None = None

    def _get_engine(self) -> BaseInferenceEngine:
        if self._engine is None:
            self._engine = EngineFactory.create(
                self.hardware_profile, role=self.model_role
            )
        return self._engine

    def _get_ocr(self) -> PersistentWinRTOCR:
        if self._ocr is None:
            self._ocr = PersistentWinRTOCR()
        return self._ocr

    def _upscale_for_ocr(self, resolved_img: Path) -> str:
        """Creates a temporary 2x contrast-enhanced PNG for higher OCR accuracy."""
        with Image.open(resolved_img) as img:
            rgb = img.convert("RGB")
            enlarged = rgb.resize(
                (rgb.width * 2, rgb.height * 2), Image.Resampling.LANCZOS
            )
            enhanced = ImageEnhance.Contrast(enlarged).enhance(1.25)
            fd, tmp_name = tempfile.mkstemp(suffix=".png", prefix="vqe_")
            os.close(fd)
            enhanced.save(tmp_name, format="PNG")
            return tmp_name

    def _read_label(self, resolved: Path, compare_original: bool = False) -> str:
        tmp_path: str | None = None
        try:
            tmp_path = self._upscale_for_ocr(resolved)
            enhanced = self._get_ocr().extract_text(tmp_path)
            if compare_original:
                return "\n".join(text for text in (self._get_ocr().extract_text(resolved), enhanced) if text)
            return enhanced or self._get_ocr().extract_text(resolved)
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

    def extract(
        self,
        image_path: Path | str,
        user_query_text: str,
    ) -> VQEResult:
        """Extracts hardware visual attributes and returns an enriched search query."""
        t0 = time.perf_counter()
        p = Path(image_path)
        resolved = p if p.is_file() else (PROJECT_ROOT / p)
        label_text: str | None = None

        if self.mode == "live_engine":
            if self.verify_windows_labels:
                try:
                    label_text = self._read_label(resolved, compare_original=True)
                except (OSError, MemoryError):
                    label_text = None
            raw_out = self._get_engine().generate(
                system_prompt=self.system_prompt,
                user_prompt="Trích xuất JSON thông tin linh kiện phần cứng trong ảnh.",
                image_path=resolved,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )
            fields = parse_vqe_json(raw_out)
        else:
            ocr_raw = self._read_label(resolved)
            fields = _extract_fields_from_ocr(ocr_raw)
            raw_out = json.dumps(fields, ensure_ascii=False)

        enriched = build_enriched_query(user_query_text, fields)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return VQEResult(
            component_type=fields.get("component_type"),
            brand=fields.get("brand"),
            model_code=fields.get("model_code"),
            connector_or_specs=fields.get("connector_or_specs"),
            ocr_text=fields.get("ocr_text"),
            enriched_query=enriched,
            latency_ms=elapsed_ms,
            raw_output=raw_out,
            label_text=label_text,
        )

    def close(self) -> None:
        if self._engine is not None:
            self._engine.unload()
            self._engine = None
        if self._ocr is not None:
            self._ocr.close()
            self._ocr = None
