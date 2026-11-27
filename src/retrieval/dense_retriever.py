"""Dense semantic vector retriever for Vietnamese-English hardware specs.

Supports two execution backends under a unified interface:
1. `bge_m3_qdrant`: Uses `BAAI/bge-m3` dense embeddings stored in Qdrant
   (server mode on remote RTX 3090 24GB or local disk mode).
2. `gpu_hybrid_biencoder`: Lightweight offline-ready 512-d dense semantic
   bi-encoder executed on PyTorch CUDA (RTX 3050 4GB) / CPU using bilingual
   Vietnamese-English hardware concept projections + character n-gram Hashing,
   persisted under `data/qdrant_local/dense_index_v1.npz`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import torch


DEFAULT_EMBED_DIM = 512

# General Vietnamese <-> English hardware domain concept bridges (corpus categories & specs).
BILINGUAL_CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "CONCEPT_GPU": (
        "gpu",
        "vga",
        "card đồ họa",
        "card đồ hoạ",
        "card màn hình",
        "đồ họa",
        "đồ hoạ",
        "vram",
        "cuda",
        "rtx",
        "radeon",
        "geforce",
        "arc",
        "gddr7",
        "gddr6",
    ),
    "CONCEPT_CPU": (
        "cpu",
        "vi xử lý",
        "bộ xử lý",
        "chip",
        "processor",
        "ryzen",
        "core ultra",
        "xeon",
        "thread",
        "luồng",
        "nhân",
        "x3d",
        "lga1851",
        "am5",
    ),
    "CONCEPT_MAINBOARD": (
        "mainboard",
        "motherboard",
        "bo mạch chủ",
        "bo mạch",
        "main",
        "chipset",
        "vrm",
        "z890",
        "x870",
        "b850",
        "b650",
        "m.2",
        "khe ram",
    ),
    "CONCEPT_RAM": (
        "ram",
        "bộ nhớ trong",
        "ddr5",
        "ddr4",
        "cudimm",
        "udimm",
        "so-dimm",
        "dimm",
        "xmp",
        "expo",
        "mt/s",
        "cas",
        "cl30",
        "cl36",
    ),
    "CONCEPT_PSU": (
        "psu",
        "nguồn",
        "bộ nguồn",
        "cục nguồn",
        "nguồn máy tính",
        "atx 3.0",
        "atx 3.1",
        "12v-2x6",
        "80 plus",
        "sfx",
        "modular",
    ),
    "CONCEPT_STORAGE": (
        "storage",
        "ssd",
        "nvme",
        "ổ cứng",
        "lưu trữ",
        "tbw",
        "iops",
        "tốc độ đọc",
        "tốc độ ghi",
        "nand",
        "pcie 5.0",
        "pcie 4.0",
    ),
    "CONCEPT_COOLING": (
        "cooling",
        "cooler",
        "tản nhiệt",
        "làm mát",
        "aio",
        "tản khí",
        "tản nước",
        "radiator",
        "ống đồng",
        "heatpipe",
        "quạt",
        "cfm",
    ),
    "CONCEPT_CASE": (
        "case",
        "vỏ máy",
        "vỏ máy tính",
        "thùng máy",
        "chassis",
        "mid-tower",
        "full-tower",
        "mini-itx",
        "khoảng trống",
        "chiều dài tối đa",
    ),
    "CONCEPT_IOT": (
        "iot",
        "edge ai",
        "sbc",
        "mcu",
        "vi điều khiển",
        "mạch nhúng",
        "ai biên",
        "jetson",
        "raspberry pi",
        "esp32",
        "stm32",
        "gpio",
        "tops",
        "npu",
    ),
    "CONCEPT_POWER": (
        "công suất",
        "tiêu thụ",
        "điện năng",
        "ăn điện",
        "tdp",
        "tbp",
        "watt",
        "nguồn khuyến nghị",
        "khuyên dùng nguồn",
        "cấp nguồn",
        "16-pin",
        "8-pin",
    ),
    "CONCEPT_DIMENSIONS": (
        "kích thước",
        "chiều dài",
        "chiều rộng",
        "chiều cao",
        "độ dài",
        "độ dày",
        "dài",
        "mm",
        "slot",
        "tương thích",
        "lắp vừa",
        "khoảng trống",
    ),
    "CONCEPT_BANDWIDTH": (
        "bus",
        "băng thông",
        "giao tiếp",
        "pcie",
        "xung nhịp",
        "boost",
        "tốc độ",
        "mhz",
        "ghz",
        "gbps",
        "cổng xuất hình",
        "hdmi",
        "dp",
    ),
}

_NON_ALNUM_RE = re.compile(r"[^0-9a-zA-ZÀ-ỹ_.\-/]+")


def _normalize_vietnamese_text(text: str) -> str:
    """Normalizes Unicode NFC and lowercases text while fixing legacy VN tone marks."""
    normalized = unicodedata.normalize("NFC", text).lower()
    # Bridge old-style vs new-style Vietnamese orthography (`hoạ` vs `họa`, `khoá` vs `khóa`).
    replacements = {
        "hoạ": "họa",
        "oạ": "ọa",
        "oà": "òa",
        "uỷ": "ủy",
        "khoá": "khóa",
        "loạ": "lọa",
    }
    for src, dst in replacements.items():
        normalized = normalized.replace(src, dst)
    return normalized


def _stable_hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    """Deterministically maps a string feature to `(index, sign)` in `[0, dim)`."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest[:4], "little")
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return val % dim, sign


def _extract_semantic_features(text: str) -> dict[str, float]:
    """Extracts weighted bilingual concepts, tokens, bigrams, and char n-grams."""
    norm = _normalize_vietnamese_text(text)
    weights: dict[str, float] = {}

    # 1. Bilingual domain concepts (highest semantic weight for cross-lingual matching)
    for concept_key, aliases in BILINGUAL_CONCEPT_SYNONYMS.items():
        hits = 0
        for alias in aliases:
            if alias in norm:
                hits += 1
        if hits > 0:
            weights[f"c:{concept_key}"] = weights.get(f"c:{concept_key}", 0.0) + min(
                2.5, 1.15 + 0.35 * hits
            )

    # 2. Alphanumeric / SKU tokens and subtokens
    clean_tokens = [
        tok.strip("._-/")
        for tok in _NON_ALNUM_RE.split(norm)
        if tok.strip("._-/")
    ]
    expanded_tokens: list[str] = []
    for tok in clean_tokens:
        expanded_tokens.append(tok)
        if "_" in tok or "-" in tok:
            subparts = [p for p in re.split(r"[_\-]+", tok) if p]
            expanded_tokens.extend(subparts)

    for tok in expanded_tokens:
        is_sku_like = bool(re.search(r"[a-z]+\d+|\d+[a-z]+", tok))
        w = 1.8 if is_sku_like else 1.0
        weights[f"w:{tok}"] = weights.get(f"w:{tok}", 0.0) + w

        # Compact alphanumeric skeleton for fuzzy SKU formatting (`rtx5090` vs `rtx-5090`)
        alnum = re.sub(r"[^a-z0-9]", "", tok)
        if len(alnum) >= 4:
            for n in (3, 4):
                if len(alnum) >= n:
                    for i in range(len(alnum) - n + 1):
                        gram = alnum[i : i + n]
                        weights[f"g{n}:{gram}"] = weights.get(f"g{n}:{gram}", 0.0) + 0.35

    # 3. Word bigrams for Vietnamese phrase precision (`công suất`, `chiều dài`, ...)
    plain_words = [t for t in norm.replace("_", " ").split() if t]
    for i in range(len(plain_words) - 1):
        bg = f"{plain_words[i]}_{plain_words[i + 1]}"
        weights[f"bg:{bg}"] = weights.get(f"bg:{bg}", 0.0) + 0.85

    return weights


class DenseVectorRetriever:
    """Dense semantic retriever supporting RTX 3050 CUDA and RTX 3090 BGE-M3 + Qdrant."""

    def __init__(
        self,
        backend: str = "gpu_hybrid_biencoder",
        embedding_model: str = "BAAI/bge-m3",
        embed_dim: int = DEFAULT_EMBED_DIM,
        device: str | None = None,
        batch_size: int = 32,
        qdrant_config: dict[str, Any] | None = None,
    ) -> None:
        self.backend = backend
        self.embedding_model = embedding_model
        self.embed_dim = int(embed_dim)
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.batch_size = int(batch_size)
        self.qdrant_config = qdrant_config or {}

        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray = np.empty((0, self.embed_dim), dtype=np.float32)
        self.feature_idf: dict[str, float] = {}
        self._emb_tensor: torch.Tensor | None = None
        self._st_model: Any = None
        self._qdrant_client: Any = None

    def _ensure_st_model(self) -> Any:
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(
                self.embedding_model,
                device=self.device,
            )
        return self._st_model

    def _compute_feature_idf(self, texts: list[str]) -> dict[str, float]:
        n_docs = len(texts)
        df_counts: dict[str, int] = {}
        for text in texts:
            feats = _extract_semantic_features(text)
            for feat in feats:
                df_counts[feat] = df_counts.get(feat, 0) + 1
        idf: dict[str, float] = {}
        for feat, df in df_counts.items():
            # Concept channels stay emphasized regardless of DF
            if feat.startswith("c:"):
                idf[feat] = 2.0
            else:
                idf[feat] = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
        return idf

    def _encode_hybrid_biencoder(self, texts: list[str]) -> np.ndarray:
        """Deterministically encodes texts into L2-normalized `float32` vectors."""
        dim = self.embed_dim
        matrix = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            feats = _extract_semantic_features(text)
            vec = matrix[row_idx]
            for feat, tf_weight in feats.items():
                idf_w = self.feature_idf.get(feat, 1.25)
                val = tf_weight * idf_w
                bucket_1, sign_1 = _stable_hash_bucket(feat, dim)
                bucket_2, sign_2 = _stable_hash_bucket(f"h2:{feat}", dim)
                vec[bucket_1] += float(val * sign_1)
                vec[bucket_2] += float(0.5 * val * sign_2)

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        matrix = (matrix / norms).astype(np.float32)
        return matrix

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encodes one or more texts according to the active backend."""
        if self.backend == "bge_m3_qdrant":
            model = self._ensure_st_model()
            vecs = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            arr = np.asarray(vecs, dtype=np.float32)
            self.embed_dim = int(arr.shape[1]) if arr.ndim == 2 and arr.shape[0] > 0 else self.embed_dim
            return arr
        return self._encode_hybrid_biencoder(texts)

    def _sync_tensor(self) -> None:
        if len(self.embeddings) == 0:
            self._emb_tensor = None
            return
        target_device = torch.device(self.device)
        self._emb_tensor = torch.from_numpy(self.embeddings).to(target_device)

    def _chunk_dense_text(self, chunk: dict[str, Any]) -> str:
        """Builds semantically rich indexing text for a chunk."""
        product_name = chunk.get("product_name", "")
        sku = chunk.get("sku", "")
        category = chunk.get("category", "")
        brand = chunk.get("brand", "")
        body = chunk.get("text", "")
        return f"{category} {brand} {product_name} {sku}\n{body}"

    def fit(self, chunks: list[dict[str, Any]]) -> "DenseVectorRetriever":
        """Builds dense vector index for the provided chunks."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.embeddings = np.empty((0, self.embed_dim), dtype=np.float32)
            self._emb_tensor = None
            return self

        texts = [self._chunk_dense_text(c) for c in self.chunks]
        if self.backend != "bge_m3_qdrant":
            self.feature_idf = self._compute_feature_idf(texts)
        self.embeddings = self.encode_texts(texts)
        self._sync_tensor()

        if self.backend == "bge_m3_qdrant" and self.qdrant_config:
            self._maybe_upsert_qdrant()
        return self

    def _maybe_upsert_qdrant(self) -> None:
        """Upserts embeddings into Qdrant when configured & `qdrant-client` is installed."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, PointStruct, VectorParams
        except ImportError:
            return

        mode = str(self.qdrant_config.get("mode", "local"))
        collection = str(self.qdrant_config.get("collection_name", "vn_hardware_specs"))
        if mode == "server":
            client = QdrantClient(
                host=self.qdrant_config.get("host", "localhost"),
                port=int(self.qdrant_config.get("port", 6333)),
            )
        else:
            q_path = Path(self.qdrant_config.get("path", "data/qdrant_local"))
            q_path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(q_path))

        self._qdrant_client = client
        dim = int(self.embeddings.shape[1])
        client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        points = [
            PointStruct(
                id=idx,
                vector=self.embeddings[idx].tolist(),
                payload={"chunk_id": chunk.get("chunk_id"), "doc_id": chunk.get("doc_id")},
            )
            for idx, chunk in enumerate(self.chunks)
        ]
        for start in range(0, len(points), 256):
            client.upsert(collection_name=collection, points=points[start : start + 256])

    @classmethod
    def from_chunks_jsonl(
        cls,
        chunks_path: Path | str,
        **kwargs: Any,
    ) -> "DenseVectorRetriever":
        """Loads chunks from JSONL and builds the dense vector index."""
        path = Path(chunks_path)
        chunks: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    chunks.append(json.loads(stripped))
        retriever = cls(**kwargs)
        return retriever.fit(chunks)

    def search(
        self,
        query: str,
        top_k: int = 20,
    ) -> list[tuple[dict[str, Any], float]]:
        """Computes exact cosine similarity on CUDA/CPU and returns top-k results."""
        if top_k <= 0 or not self.chunks:
            return []

        query_vec = self.encode_texts([query])
        if self._emb_tensor is None:
            self._sync_tensor()
        assert self._emb_tensor is not None

        with torch.no_grad():
            q_tensor = torch.from_numpy(query_vec).to(self._emb_tensor.device)
            sims = torch.matmul(self._emb_tensor, q_tensor.squeeze(0)).detach().cpu().numpy()

        limit = min(top_k, len(self.chunks))
        sorted_indices = sorted(
            range(len(self.chunks)),
            key=lambda idx: (-float(sims[idx]), str(self.chunks[idx].get("chunk_id", idx))),
        )[:limit]
        return [(self.chunks[idx], float(sims[idx])) for idx in sorted_indices]

    def save(self, path: Path | str) -> Path:
        """Persists embeddings (`dense_index_v1.npz`) and chunk metadata JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, embeddings=self.embeddings)

        meta_path = target.with_suffix(".meta.json")
        meta = {
            "backend": self.backend,
            "embedding_model": self.embedding_model,
            "embed_dim": int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else self.embed_dim,
            "feature_idf": self.feature_idf,
            "chunks": self.chunks,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def load(
        cls,
        path: Path | str,
        device: str | None = None,
    ) -> "DenseVectorRetriever":
        """Restores dense embeddings and chunk metadata from disk."""
        source = Path(path)
        meta_path = source.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        retriever = cls(
            backend=meta.get("backend", "gpu_hybrid_biencoder"),
            embedding_model=meta.get("embedding_model", "BAAI/bge-m3"),
            embed_dim=int(meta.get("embed_dim", DEFAULT_EMBED_DIM)),
            device=device,
        )
        with np.load(source) as data:
            retriever.embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        retriever.feature_idf = meta.get("feature_idf", {})
        retriever.chunks = meta.get("chunks", [])
        retriever._sync_tensor()
        return retriever
