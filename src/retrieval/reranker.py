"""Vietnamese cross-interaction reranker for Top-20 -> Top-4 candidate refinement.

Supports two backends:
1. `cross_encoder`: Runs HuggingFace `AITeamVN/Vietnamese_Reranker` on CUDA/CPU
   (primarily for RTX 3090 24GB server runs or local cached checkpoints).
2. `technical_cross_interaction`: Lightweight offline cross-attention-inspired
   hardware entity, variant-suffix (`Ti`, `SUPER`, `XT`, `X3D`, `D4`, `DDR5`,
   `SFX`), brand, and Vietnamese spec-attribute reranker for RTX 3050 4GB.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import torch


# Distinctive hardware variant tokens that must not be conflated.
VARIANT_SUFFIX_TOKENS: tuple[str, ...] = (
    "ti",
    "super",
    "xtx",
    "xt",
    "x3d",
    "oc",
    "pro",
    "ultra",
    "plus",
    "max",
    "mini",
    "sfx-l",
    "sfx",
    "ddr5",
    "ddr4",
    "d4",
    "d5",
    "cudimm",
    "udimm",
    "sodimm",
    "wifi",
    "itx",
    "m-atx",
    "atx",
    "e-atx",
    "white",
    "black",
    "se",
)

# Mutually exclusive variant families (presence of one while query specifies another triggers penalty).
CONFLICTING_VARIANT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("ddr4", "d4", "ddr5", "d5", "cudimm"),
    ("sfx", "atx", "sfx-l"),
    ("mini-itx", "m-atx", "atx", "e-atx"),
    ("super", "ti"),
)


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFC", text).lower()
    for src, dst in (("hoạ", "họa"), ("khoá", "khóa"), ("oạ", "ọa")):
        s = s.replace(src, dst)
    return s


def _extract_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[0-9a-zA-ZÀ-ỹ]+(?:[.\-][0-9a-zA-ZÀ-ỹ]+)*", _norm(text)) if t]


def _extract_model_numbers(text: str) -> set[str]:
    """Extracts hardware model/spec identifiers containing digits (`5090`, `9950x3d`, `32gb`)."""
    normed = _norm(text)
    raw = re.findall(r"\b[a-z]*\d+[a-z0-9]*\b", normed)
    return {tok for tok in raw if len(tok) >= 2}


class VietnameseReranker:
    """Reranks RRF Top-N candidates down to final Top-K precision contexts."""

    def __init__(
        self,
        model_name: str = "AITeamVN/Vietnamese_Reranker",
        backend: str = "technical_cross_interaction",
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.max_length = int(max_length)
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_cross_encoder(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        ).to(self.device)
        self._model.eval()

    def _score_cross_encoder(
        self,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> list[float]:
        self._ensure_cross_encoder()
        pairs = [[query, str(c.get("text", ""))] for c in candidates]
        inputs = self._tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self._model(**inputs, return_dict=True).logits.view(-1).float()
        return [float(x) for x in logits.detach().cpu().tolist()]

    def _score_technical_pair(
        self,
        query: str,
        chunk: dict[str, Any],
        rrf_score: float = 0.0,
    ) -> float:
        """Scores fine-grained cross-term, SKU, suffix, and spec row alignment."""
        q_norm = _norm(query)
        q_compact = re.sub(r"[^a-z0-9]", "", q_norm)
        q_tokens = set(_extract_tokens(q_norm))
        q_nums = _extract_model_numbers(q_norm)

        sku = _norm(str(chunk.get("sku", "")))
        sku_compact = re.sub(r"[^a-z0-9]", "", sku)
        title = _norm(str(chunk.get("product_name", "")))
        brand = _norm(str(chunk.get("brand", "")))
        category = _norm(str(chunk.get("category", "")))
        body = _norm(str(chunk.get("text", "")))

        title_tokens = set(_extract_tokens(f"{title} {sku}"))
        body_tokens = set(_extract_tokens(body))
        title_nums = _extract_model_numbers(f"{title} {sku}")

        # Baseline signal from RRF fusion scaled cleanly
        score = float(rrf_score) * 40.0

        # 1. Exact SKU substring match (highest precision anchor)
        if sku and sku in q_norm:
            score += 4.5
        elif sku_compact and len(sku_compact) >= 5 and sku_compact in q_compact:
            score += 3.8

        # 2. Brand match / mismatch check
        if brand:
            brand_tokens = set(_extract_tokens(brand))
            if brand_tokens & q_tokens:
                score += 1.4

        # 3. Model number & numeric spec overlap (`5090`, `9950x3d`, `z890`, `32gb`, etc.)
        if q_nums:
            matched_title_nums = q_nums & title_nums
            matched_body_nums = q_nums & _extract_model_numbers(body)
            score += 1.6 * len(matched_title_nums)
            score += 0.45 * len(matched_body_nums - matched_title_nums)

            # Check primary model digits in title vs query (penalize `5080` when query wants `5090`)
            q_model_digits = {n for n in q_nums if len(re.sub(r"\D", "", n)) >= 3}
            title_model_digits = {n for n in title_nums if len(re.sub(r"\D", "", n)) >= 3}
            if q_model_digits and title_model_digits:
                if not (q_model_digits & title_model_digits):
                    score -= 1.8

        # 4. Variant suffix discrimination (`Ti`, `SUPER`, `X3D`, `OC`, `D4`, `DDR5`, `SFX`, ...)
        for suffix in VARIANT_SUFFIX_TOKENS:
            q_has = suffix in q_tokens
            t_has = suffix in title_tokens
            if q_has and t_has:
                score += 1.3
            elif q_has and not t_has and suffix not in body_tokens:
                score -= 1.2
            elif (not q_has) and t_has and suffix in ("ti", "super", "xtx", "x3d", "sfx", "ddr4", "d4"):
                # Avoid returning e.g. RTX 5070 Ti when query explicitly asked for base RTX 5070
                if q_nums & title_nums:
                    score -= 0.75

        for group in CONFLICTING_VARIANT_GROUPS:
            q_group = {g for g in group if g in q_tokens}
            t_group = {g for g in group if g in title_tokens}
            if q_group and t_group and not (q_group & t_group):
                score -= 2.0

        # 5. Category alignment boost when query explicitly names hardware category
        cat_keywords: dict[str, tuple[str, ...]] = {
            "gpu": ("gpu", "vga", "card đồ họa", "card màn hình"),
            "cpu": ("cpu", "vi xử lý", "bộ xử lý"),
            "mainboard": ("mainboard", "motherboard", "bo mạch chủ", "bo mạch"),
            "ram": ("ram", "bộ nhớ trong", "cudimm", "dimm"),
            "psu": ("psu", "bộ nguồn", "cục nguồn", "nguồn máy tính"),
            "storage": ("ssd", "nvme", "ổ cứng", "lưu trữ"),
            "cooling": ("tản nhiệt", "cooler", "aio", "radiator"),
            "case": ("case", "vỏ máy", "thùng máy", "chassis"),
            "iot": ("iot", "vi điều khiển", "mạch nhúng", "sbc", "jetson", "esp32", "raspberry"),
        }
        for cat_key, aliases in cat_keywords.items():
            if category == cat_key and any(alias in q_norm for alias in aliases):
                score += 0.65

        # 6. Cross-token & Vietnamese spec phrase overlap with document body
        meaningful_q = {t for t in q_tokens if len(t) >= 2}
        if meaningful_q:
            title_cov = len(meaningful_q & title_tokens) / float(len(meaningful_q))
            body_cov = len(meaningful_q & body_tokens) / float(len(meaningful_q))
            score += 2.2 * title_cov + 1.5 * body_cov

        return float(score)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[dict[str, Any], float]],
        top_n: int = 4,
    ) -> list[tuple[dict[str, Any], float]]:
        """Reranks `(chunk_dict, rrf_score)` candidates and returns top-n."""
        if top_n <= 0 or not candidates:
            return []

        chunks = [c for c, _ in candidates]
        if self.backend == "cross_encoder":
            scores = self._score_cross_encoder(query, chunks)
        else:
            scores = [
                self._score_technical_pair(query, chunk, rrf_score=rrf_score)
                for chunk, rrf_score in candidates
            ]

        indexed = list(enumerate(scores))
        indexed.sort(
            key=lambda item: (
                -float(item[1]),
                str(chunks[item[0]].get("chunk_id", item[0])),
            )
        )
        return [(chunks[idx], float(score)) for idx, score in indexed[:top_n]]
