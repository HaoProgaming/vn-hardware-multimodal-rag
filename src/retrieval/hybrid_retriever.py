"""Hybrid Retrieval pipeline: BM25 + Dense Vector + RRF (k=60) + Reranker.

Unifies `BM25OkapiIndex`, `DenseVectorRetriever`, and `VietnameseReranker`
for both offline validation (BM25-only, Dense-only, RRF, RRF+Rerank) and
production RAG / Ablation inference on RTX 3050 4GB or RTX 3090 24GB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

from src.retrieval.bm25_index import BM25OkapiIndex
from src.retrieval.dense_retriever import DenseVectorRetriever
from src.retrieval.reranker import VietnameseReranker
from src.retrieval.vn_tokenizer import HardwareVietnameseTokenizer
from src.utils.hardware import PROJECT_ROOT


@dataclass
class RetrievedChunk:
    """Structured retrieval candidate with multi-stage ranking trace."""

    chunk_id: str
    doc_id: str
    product_name: str
    sku: str
    category: str
    brand: str
    text: str
    bm25_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    final_rank: int = 0
    raw_chunk: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Serializes trace fields (excluding bulky raw token lists) for JSONL logs."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "product_name": self.product_name,
            "sku": self.sku,
            "category": self.category,
            "brand": self.brand,
            "bm25_rank": self.bm25_rank,
            "dense_rank": self.dense_rank,
            "bm25_score": round(float(self.bm25_score), 6),
            "dense_score": round(float(self.dense_score), 6),
            "rrf_score": round(float(self.rrf_score), 6),
            "rerank_score": round(float(self.rerank_score), 6),
            "final_rank": int(self.final_rank),
        }


def reciprocal_rank_fusion(
    bm25_results: list[tuple[dict[str, Any], float]],
    dense_results: list[tuple[dict[str, Any], float]],
    rrf_k: int = 60,
    w_bm25: float = 0.5,
    w_dense: float = 0.5,
) -> list[dict[str, Any]]:
    """Fuses BM25 and Dense rankings via weighted Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, dict[str, Any]] = {}

    for rank_idx, (chunk, score) in enumerate(bm25_results, start=1):
        cid = str(chunk.get("chunk_id"))
        entry = merged.setdefault(
            cid,
            {
                "chunk": chunk,
                "bm25_rank": None,
                "dense_rank": None,
                "bm25_score": 0.0,
                "dense_score": 0.0,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_rank"] = rank_idx
        entry["bm25_score"] = float(score)
        entry["rrf_score"] += float(w_bm25) / float(rrf_k + rank_idx)

    for rank_idx, (chunk, score) in enumerate(dense_results, start=1):
        cid = str(chunk.get("chunk_id"))
        entry = merged.setdefault(
            cid,
            {
                "chunk": chunk,
                "bm25_rank": None,
                "dense_rank": None,
                "bm25_score": 0.0,
                "dense_score": 0.0,
                "rrf_score": 0.0,
            },
        )
        entry["dense_rank"] = rank_idx
        entry["dense_score"] = float(score)
        entry["rrf_score"] += float(w_dense) / float(rrf_k + rank_idx)

    fused = list(merged.values())
    fused.sort(key=lambda item: (-float(item["rrf_score"]), str(item["chunk"].get("chunk_id"))))
    return fused


class HybridRetriever:
    """Two-stage Hybrid Retrieval (BM25 + Dense -> RRF -> Cross-Reranker)."""

    def __init__(
        self,
        bm25_index: BM25OkapiIndex,
        dense_retriever: DenseVectorRetriever,
        reranker: VietnameseReranker | None = None,
        tokenizer: HardwareVietnameseTokenizer | None = None,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
        rrf_k: int = 60,
        w_bm25: float = 0.5,
        w_dense: float = 0.5,
        rerank_top_n: int = 4,
    ) -> None:
        self.bm25_index = bm25_index
        self.dense_retriever = dense_retriever
        self.reranker = reranker or VietnameseReranker()
        self.tokenizer = tokenizer or HardwareVietnameseTokenizer()
        self.bm25_top_k = int(bm25_top_k)
        self.dense_top_k = int(dense_top_k)
        self.rrf_k = int(rrf_k)
        self.w_bm25 = float(w_bm25)
        self.w_dense = float(w_dense)
        self.rerank_top_n = int(rerank_top_n)

    @classmethod
    def from_config(
        cls,
        pipeline_config: dict[str, Any],
        hardware_profile: dict[str, Any],
        qdrant_dir: Path | str | None = None,
        chunks_path: Path | str | None = None,
        use_hf_models: bool = False,
        persist_if_missing: bool = True,
    ) -> "HybridRetriever":
        """Builds or loads persisted HybridRetriever indexes from YAML configs."""
        ret_cfg = pipeline_config.get("retrieval", {})
        hw_ret_cfg = hardware_profile.get("retrieval", {})

        resolved_chunks = Path(
            chunks_path or (PROJECT_ROOT / "data/processed_chunks/hardware_chunks_v1.jsonl")
        )
        resolved_qdrant = Path(
            qdrant_dir
            or hw_ret_cfg.get("qdrant", {}).get("path")
            or "data/qdrant_local"
        )
        if not resolved_qdrant.is_absolute():
            resolved_qdrant = PROJECT_ROOT / resolved_qdrant

        bm25_path = resolved_qdrant / "bm25_index_v1.pkl"
        dense_path = resolved_qdrant / "dense_index_v1.npz"

        tokenizer = HardwareVietnameseTokenizer()

        if bm25_path.exists():
            bm25_index = BM25OkapiIndex.load(bm25_path)
        else:
            bm25_index = BM25OkapiIndex.from_chunks_jsonl(
                resolved_chunks, tokenizer=tokenizer
            )
            if persist_if_missing:
                bm25_index.save(bm25_path)

        dense_backend = "bge_m3_qdrant" if use_hf_models else "gpu_hybrid_biencoder"
        reranker_backend = "cross_encoder" if use_hf_models else "technical_cross_interaction"
        embedding_model = str(hw_ret_cfg.get("embedding_model", "BAAI/bge-m3"))
        reranker_model = str(
            hw_ret_cfg.get("reranker_model", "AITeamVN/Vietnamese_Reranker")
        )
        embed_device = hw_ret_cfg.get("embedding_device")
        rerank_device = hw_ret_cfg.get("reranker_device")
        batch_size = int(hw_ret_cfg.get("embedding_batch_size", 32))

        dense_loaded = False
        if dense_path.exists() and dense_path.with_suffix(".meta.json").exists():
            loaded_dense = DenseVectorRetriever.load(dense_path, device=embed_device)
            if loaded_dense.backend == dense_backend:
                dense_retriever = loaded_dense
                dense_loaded = True
        if not dense_loaded:
            dense_retriever = DenseVectorRetriever.from_chunks_jsonl(
                resolved_chunks,
                backend=dense_backend,
                embedding_model=embedding_model,
                device=embed_device,
                batch_size=batch_size,
                qdrant_config=hw_ret_cfg.get("qdrant"),
            )
            if persist_if_missing:
                dense_retriever.save(dense_path)

        reranker = VietnameseReranker(
            model_name=reranker_model,
            backend=reranker_backend,
            device=rerank_device,
        )

        rrf_weights = ret_cfg.get("rrf_weights", {"bm25": 0.5, "dense": 0.5})
        return cls(
            bm25_index=bm25_index,
            dense_retriever=dense_retriever,
            reranker=reranker,
            tokenizer=tokenizer,
            bm25_top_k=int(ret_cfg.get("bm25_top_k", 20)),
            dense_top_k=int(ret_cfg.get("dense_top_k", 20)),
            rrf_k=int(ret_cfg.get("rrf_k", 60)),
            w_bm25=float(rrf_weights.get("bm25", 0.5)),
            w_dense=float(rrf_weights.get("dense", 0.5)),
            rerank_top_n=int(ret_cfg.get("rerank_top_n", 4)),
        )

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        top_n: int | None = None,
        w_bm25: float | None = None,
        w_dense: float | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        """Runs retrieval (`bm25`, `dense`, `hybrid_rrf`, or `hybrid_rerank`)."""
        t0 = time.perf_counter()
        target_n = int(top_n if top_n is not None else self.rerank_top_n)
        bm25_weight = float(w_bm25 if w_bm25 is not None else self.w_bm25)
        dense_weight = float(w_dense if w_dense is not None else self.w_dense)

        if mode == "bm25":
            bm25_res = self.bm25_index.search(
                query, top_k=max(target_n, self.bm25_top_k), tokenizer=self.tokenizer
            )
            items = [
                self._build_item(
                    chunk=c,
                    bm25_rank=idx,
                    bm25_score=s,
                    final_rank=idx,
                )
                for idx, (c, s) in enumerate(bm25_res[:target_n], start=1)
            ]
            return items, (time.perf_counter() - t0) * 1000.0

        if mode == "dense":
            dense_res = self.dense_retriever.search(
                query, top_k=max(target_n, self.dense_top_k)
            )
            items = [
                self._build_item(
                    chunk=c,
                    dense_rank=idx,
                    dense_score=s,
                    final_rank=idx,
                )
                for idx, (c, s) in enumerate(dense_res[:target_n], start=1)
            ]
            return items, (time.perf_counter() - t0) * 1000.0

        bm25_res = self.bm25_index.search(
            query, top_k=self.bm25_top_k, tokenizer=self.tokenizer
        )
        dense_res = self.dense_retriever.search(query, top_k=self.dense_top_k)
        fused = reciprocal_rank_fusion(
            bm25_res,
            dense_res,
            rrf_k=self.rrf_k,
            w_bm25=bm25_weight,
            w_dense=dense_weight,
        )

        if mode == "hybrid_rrf":
            items = [
                self._build_item(
                    chunk=entry["chunk"],
                    bm25_rank=entry["bm25_rank"],
                    dense_rank=entry["dense_rank"],
                    bm25_score=entry["bm25_score"],
                    dense_score=entry["dense_score"],
                    rrf_score=entry["rrf_score"],
                    final_rank=idx,
                )
                for idx, entry in enumerate(fused[:target_n], start=1)
            ]
            return items, (time.perf_counter() - t0) * 1000.0

        if mode != "hybrid_rerank":
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        rerank_pool = fused[: max(self.bm25_top_k, target_n)]
        entry_by_cid = {
            str(entry["chunk"].get("chunk_id")): entry for entry in rerank_pool
        }
        reranked = self.reranker.rerank(
            query,
            [(entry["chunk"], entry["rrf_score"]) for entry in rerank_pool],
            top_n=target_n,
        )
        items = []
        for idx, (chunk, r_score) in enumerate(reranked, start=1):
            meta = entry_by_cid.get(str(chunk.get("chunk_id")), {})
            items.append(
                self._build_item(
                    chunk=chunk,
                    bm25_rank=meta.get("bm25_rank"),
                    dense_rank=meta.get("dense_rank"),
                    bm25_score=float(meta.get("bm25_score", 0.0)),
                    dense_score=float(meta.get("dense_score", 0.0)),
                    rrf_score=float(meta.get("rrf_score", 0.0)),
                    rerank_score=float(r_score),
                    final_rank=idx,
                )
            )
        return items, (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _build_item(
        chunk: dict[str, Any],
        bm25_rank: int | None = None,
        dense_rank: int | None = None,
        bm25_score: float = 0.0,
        dense_score: float = 0.0,
        rrf_score: float = 0.0,
        rerank_score: float = 0.0,
        final_rank: int = 0,
    ) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=str(chunk.get("chunk_id", "")),
            doc_id=str(chunk.get("doc_id", "")),
            product_name=str(chunk.get("product_name", "")),
            sku=str(chunk.get("sku", "")),
            category=str(chunk.get("category", "")),
            brand=str(chunk.get("brand", "")),
            text=str(chunk.get("text", "")),
            bm25_rank=bm25_rank,
            dense_rank=dense_rank,
            bm25_score=bm25_score,
            dense_score=dense_score,
            rrf_score=rrf_score,
            rerank_score=rerank_score,
            final_rank=final_rank,
            raw_chunk=chunk,
        )
