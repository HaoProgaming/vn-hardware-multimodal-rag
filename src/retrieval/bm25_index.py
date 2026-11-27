"""Okapi BM25 sparse index over Spec-aware hardware chunks.

Indexes pre-computed `bm25_tokens` from `data/processed_chunks/hardware_chunks_v1.jsonl`
(preserving English hardware SKUs alongside Vietnamese word-segmented tokens)
and supports fast deterministic top-k lexical retrieval plus pickle persistence
under `data/qdrant_local/`.
"""

from __future__ import annotations

import json
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.retrieval.vn_tokenizer import HardwareVietnameseTokenizer


def _normalize_tokens(tokens: list[str]) -> list[str]:
    """Lowercases tokens while filtering empty whitespace entries."""
    return [tok.strip().lower() for tok in tokens if tok and tok.strip()]


class BM25OkapiIndex:
    """Deterministic Okapi BM25 retriever with inverted index storage."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.chunks: list[dict[str, Any]] = []
        self.doc_len: np.ndarray = np.empty(0, dtype=np.float32)
        self.avgdl: float = 0.0
        self.idf: dict[str, float] = {}
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._tokenizer: HardwareVietnameseTokenizer | None = None

    def _get_tokenizer(
        self, tokenizer: HardwareVietnameseTokenizer | None = None
    ) -> HardwareVietnameseTokenizer:
        if tokenizer is not None:
            return tokenizer
        if self._tokenizer is None:
            self._tokenizer = HardwareVietnameseTokenizer()
        return self._tokenizer

    def fit(
        self,
        chunks: list[dict[str, Any]],
        tokenizer: HardwareVietnameseTokenizer | None = None,
    ) -> "BM25OkapiIndex":
        """Builds Okapi BM25 IDF weights and inverted postings from chunk dicts."""
        self.chunks = list(chunks)
        n_docs = len(self.chunks)
        if n_docs == 0:
            self.doc_len = np.empty(0, dtype=np.float32)
            self.avgdl = 0.0
            self.idf = {}
            self.postings = {}
            return self

        lengths = np.zeros(n_docs, dtype=np.float32)
        term_postings: dict[str, list[tuple[int, int]]] = {}

        for doc_idx, chunk in enumerate(self.chunks):
            raw_tokens = chunk.get("bm25_tokens")
            if not raw_tokens:
                tok = self._get_tokenizer(tokenizer)
                raw_tokens = tok.tokenize(str(chunk.get("text", "")))
            tokens = _normalize_tokens(raw_tokens)
            lengths[doc_idx] = float(len(tokens))
            if not tokens:
                continue
            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                term_postings.setdefault(term, []).append((doc_idx, tf))

        self.doc_len = lengths
        self.avgdl = float(lengths.mean()) if n_docs > 0 else 0.0
        if self.avgdl <= 0.0:
            self.avgdl = 1.0

        self.idf = {}
        self.postings = {}
        for term, entries in term_postings.items():
            df = len(entries)
            # Non-negative Lucene/ATIRE Robertson-Sparck Jones IDF
            self.idf[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            doc_ids = np.array([e[0] for e in entries], dtype=np.int32)
            tfs = np.array([e[1] for e in entries], dtype=np.float32)
            self.postings[term] = (doc_ids, tfs)

        return self

    @classmethod
    def from_chunks_jsonl(
        cls,
        chunks_path: Path | str,
        tokenizer: HardwareVietnameseTokenizer | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25OkapiIndex":
        """Loads chunks from a JSONL file and fits the BM25 index."""
        path = Path(chunks_path)
        chunks: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    chunks.append(json.loads(stripped))
        index = cls(k1=k1, b=b)
        return index.fit(chunks, tokenizer=tokenizer)

    def _prepare_query_tokens(
        self,
        query: str | list[str],
        tokenizer: HardwareVietnameseTokenizer | None = None,
    ) -> list[str]:
        if isinstance(query, str):
            tok = self._get_tokenizer(tokenizer)
            raw_tokens = tok.tokenize(query)
        else:
            raw_tokens = list(query)
        return _normalize_tokens(raw_tokens)

    def score_all(
        self,
        query: str | list[str],
        tokenizer: HardwareVietnameseTokenizer | None = None,
    ) -> np.ndarray:
        """Computes Okapi BM25 scores across all indexed chunks."""
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        if n_docs == 0:
            return scores

        query_tokens = self._prepare_query_tokens(query, tokenizer=tokenizer)
        if not query_tokens:
            return scores

        norm_factor = 1.0 - self.b + self.b * (self.doc_len / self.avgdl)
        k1 = self.k1
        query_tf = Counter(query_tokens)

        for term, q_weight in query_tf.items():
            posting = self.postings.get(term)
            if posting is None:
                continue
            doc_ids, tfs = posting
            idf = self.idf[term]
            denom = tfs + k1 * norm_factor[doc_ids]
            term_scores = idf * (tfs * (k1 + 1.0) / denom) * float(q_weight)
            scores[doc_ids] += term_scores.astype(np.float32)

        return scores

    def search(
        self,
        query: str | list[str],
        top_k: int = 20,
        tokenizer: HardwareVietnameseTokenizer | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Returns top-k `(chunk_dict, bm25_score)` pairs sorted deterministically."""
        if top_k <= 0 or not self.chunks:
            return []

        scores = self.score_all(query, tokenizer=tokenizer)
        # Deterministic tie-breaking by chunk_id / document order
        positive_indices = np.flatnonzero(scores > 0.0)
        if len(positive_indices) == 0:
            return []

        sorted_indices = sorted(
            positive_indices.tolist(),
            key=lambda idx: (-float(scores[idx]), str(self.chunks[idx].get("chunk_id", idx))),
        )[:top_k]

        return [(self.chunks[idx], float(scores[idx])) for idx in sorted_indices]

    def save(self, path: Path | str) -> Path:
        """Persists the fitted BM25 index to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "chunks": self.chunks,
            "doc_len": self.doc_len,
            "avgdl": self.avgdl,
            "idf": self.idf,
            "postings": self.postings,
        }
        with target.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return target

    @classmethod
    def load(cls, path: Path | str) -> "BM25OkapiIndex":
        """Restores a persisted BM25 index from disk."""
        source = Path(path)
        with source.open("rb") as handle:
            payload = pickle.load(handle)
        index = cls(k1=payload["k1"], b=payload["b"])
        index.chunks = payload["chunks"]
        index.doc_len = payload["doc_len"]
        index.avgdl = payload["avgdl"]
        index.idf = payload["idf"]
        index.postings = payload["postings"]
        return index
