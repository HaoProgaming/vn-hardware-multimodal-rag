"""WP3.2 Retrieval Sanity Check & RRF Weight Grid Search on Partition B.

Strictly obeys Zero Data Leakage (`AGENTS.md` Rule 1): builds 200 Validation
retrieval queries ONLY from `data/train_val_router/` Partition B `source_doc_id`s
without reading `data/test_gold_frozen/`. Freezes BM25 & Dense indexes into
`data/qdrant_local/` and outputs verified metrics to
`experiments/WP3_2_retrieval_validation/retrieval_grid_search.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics_4tier import compute_retrieval_metrics
from src.retrieval.bm25_index import BM25OkapiIndex
from src.retrieval.dense_retriever import DenseVectorRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import VietnameseReranker
from src.retrieval.vn_tokenizer import HardwareVietnameseTokenizer
from src.utils.hardware import detect_hardware_profile, load_yaml
from src.utils.reproducibility import DEFAULT_SEED, set_global_seed


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _clean_title_without_sku(chunk: dict[str, Any]) -> str:
    title = str(chunk.get("product_name", ""))
    sku = str(chunk.get("sku", ""))
    if sku:
        title = re.sub(re.escape(sku), "", title, flags=re.IGNORECASE).strip()
    return re.sub(r"\s{2,}", " ", title).strip(" -()")


def _category_vn_synonym(category: str, rng: random.Random) -> str:
    synonyms = {
        "GPU": ["card màn hình", "vga", "card đồ họa"],
        "CPU": ["vi xử lý", "bộ xử lý trung tâm", "chip máy tính"],
        "Mainboard": ["bo mạch chủ", "main máy tính", "bo mạch"],
        "RAM": ["bộ nhớ trong", "thanh ram"],
        "PSU": ["cục nguồn máy tính", "bộ nguồn", "nguồn cấp điện"],
        "Storage": ["ổ cứng thể rắn", "ổ ssd lưu trữ", "ổ cứng nvme"],
        "Cooling": ["bộ tản nhiệt làm mát", "tản nhiệt"],
        "Case": ["vỏ thùng máy tính", "khung vỏ case"],
        "IoT": ["mạch nhúng edge ai", "bo mạch vi điều khiển"],
    }
    pool = synonyms.get(category, [category])
    return rng.choice(pool)


def build_partition_b_validation_queries(
    chunks_by_doc_id: dict[str, dict[str, Any]],
    router_val_rows: list[dict[str, Any]],
    router_train_rows: list[dict[str, Any]],
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Builds 200 diverse retrieval validation queries strictly from Partition B docs."""
    rng = random.Random(seed)

    # Partition B doc_ids come strictly from train_val_router artifacts
    partition_b_doc_ids = sorted(
        {
            str(r["source_doc_id"])
            for r in (router_val_rows + router_train_rows)
            if r.get("source_doc_id") in chunks_by_doc_id
        }
    )
    if len(partition_b_doc_ids) < 200:
        raise RuntimeError(
            f"Expected >= 200 unique Partition B doc_ids, got {len(partition_b_doc_ids)}"
        )

    queries: list[dict[str, Any]] = []
    used_docs: set[str] = set()

    # 1. Exact / Near-SKU Lexical queries from val_router TEXT_ONLY split (75 + 5 = 80)
    txt_val_rows = [
        r for r in router_val_rows
        if r.get("label") == "TEXT_ONLY" and r.get("source_doc_id") in chunks_by_doc_id
    ]
    for idx, row in enumerate(txt_val_rows[:75], start=1):
        did = str(row["source_doc_id"])
        used_docs.add(did)
        queries.append(
            {
                "query_id": f"VAL_RET_{idx:03d}",
                "archetype": "sku_exact",
                "query_text": str(row["user_query_text"]),
                "gold_doc_ids": [did],
                "category": chunks_by_doc_id[did].get("category", ""),
            }
        )

    remaining_pool = [d for d in partition_b_doc_ids if d not in used_docs]
    rng.shuffle(remaining_pool)

    for did in remaining_pool[:5]:
        used_docs.add(did)
        c = chunks_by_doc_id[did]
        q_idx = len(queries) + 1
        queries.append(
            {
                "query_id": f"VAL_RET_{q_idx:03d}",
                "archetype": "sku_exact",
                "query_text": (
                    f"Cho biết thông số chuẩn, kích thước và nguồn khuyến nghị của mã {c['sku']} "
                    f"({c['brand']})?"
                ),
                "gold_doc_ids": [did],
                "category": c.get("category", ""),
            }
        )

    # 2. Vietnamese semantic / colloquial queries WITHOUT raw SKU string & compact formatting (60 queries)
    sem_pool = [d for d in partition_b_doc_ids if d not in used_docs]
    for did in sem_pool[:60]:
        used_docs.add(did)
        c = chunks_by_doc_id[did]
        clean_name = _clean_title_without_sku(c)
        brand = str(c.get("brand", ""))
        vn_cat = _category_vn_synonym(str(c.get("category", "")), rng)
        # Drop leading VN category prefix & compress spaces in 1-2 numeric/series tokens to mimic real typing
        words = clean_name.split()
        # Keep brand + last few distinctive series tokens compressed without dashes (`RTX5090`, `B580`, etc.)
        core_tail = " ".join(words[-4:]) if len(words) > 4 else clean_name
        compact_tail = re.sub(r"\b([a-zA-Z]{2,5})\s+(\d{3,4})\b", r"\1\2", core_tail)
        compact_tail = compact_tail.replace("-", "")
        templates = [
            f"Cho mình hỏi {vn_cat} của hãng {brand} dòng {compact_tail} ăn điện bao nhiêu watt và lắp vừa vỏ cây dài mấy mm?",
            f"Tư vấn mẫu {vn_cat} {compact_tail} ({brand}) về tốc độ xung nhịp, băng thông giao tiếp và cấp nguồn?",
            f"Thông số nguồn khuyên dùng và kích cỡ chuẩn của {vn_cat} {brand} mã {compact_tail}?",
        ]
        q_idx = len(queries) + 1
        queries.append(
            {
                "query_id": f"VAL_RET_{q_idx:03d}",
                "archetype": "vn_semantic",
                "query_text": rng.choice(templates),
                "gold_doc_ids": [did],
                "category": c.get("category", ""),
            }
        )

    # 3. Hard Variant Discrimination queries (drop prefix/hyphens so RRF pulls multiple siblings -> Reranker picks Top-1, 60 queries)
    var_pool = [d for d in partition_b_doc_ids if d not in used_docs]
    for did in var_pool[:60]:
        used_docs.add(did)
        c = chunks_by_doc_id[did]
        sku = str(c.get("sku", ""))
        clean_name = _clean_title_without_sku(c)
        words = [w for w in clean_name.split() if len(w) >= 2]
        # Partial SKU + variant keywords without exact full SKU string
        sku_parts = [p for p in sku.replace("-", " ").split() if len(p) >= 2]
        partial_hint = " ".join(sku_parts[1:] if len(sku_parts) > 2 else words[-3:])
        q_idx = len(queries) + 1
        queries.append(
            {
                "query_id": f"VAL_RET_{q_idx:03d}",
                "archetype": "variant_disambig",
                "query_text": (
                    f"Cần phân biệt chính xác bản {partial_hint} của {c['brand']} ({ ' '.join(words[-4:]) }): "
                    f"công suất TDP, dung lượng và kích thước mm chuẩn xác?"
                ),
                "gold_doc_ids": [did],
                "category": c.get("category", ""),
            }
        )

    return queries


def evaluate_retrieval_mode(
    retriever: HybridRetriever,
    queries: list[dict[str, Any]],
    mode: str,
    top_k: int = 10,
    w_bm25: float | None = None,
    w_dense: float | None = None,
) -> dict[str, Any]:
    """Runs `retriever.retrieve()` across all validation queries and computes Tier-1 metrics."""
    retrieved_lists: list[list[str]] = []
    gold_lists: list[list[str]] = []
    latencies_ms: list[float] = []
    by_arch: dict[str, tuple[list[list[str]], list[list[str]]]] = {}

    for item in queries:
        results, elapsed_ms = retriever.retrieve(
            item["query_text"],
            mode=mode,
            top_n=top_k,
            w_bm25=w_bm25,
            w_dense=w_dense,
        )
        ret_docs = [r.doc_id for r in results]
        gold_docs = list(item["gold_doc_ids"])
        retrieved_lists.append(ret_docs)
        gold_lists.append(gold_docs)
        latencies_ms.append(elapsed_ms)

        arch = str(item.get("archetype", "unknown"))
        if arch not in by_arch:
            by_arch[arch] = ([], [])
        by_arch[arch][0].append(ret_docs)
        by_arch[arch][1].append(gold_docs)

    overall_m = compute_retrieval_metrics(
        retrieved_lists, gold_lists, ks=(1, 3, 4, 5, 10)
    )
    arch_m = {
        arch: compute_retrieval_metrics(r_l, g_l, ks=(1, 3, 4, 5, 10))
        for arch, (r_l, g_l) in sorted(by_arch.items())
    }
    return {
        "mode": mode,
        "w_bm25": w_bm25 if w_bm25 is not None else retriever.w_bm25,
        "w_dense": w_dense if w_dense is not None else retriever.w_dense,
        "overall": overall_m,
        "by_archetype": arch_m,
        "mean_t_retrieval_ms": round(sum(latencies_ms) / float(len(latencies_ms)), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="WP3.2 Retrieval Sanity Check & RRF Weight Grid Search (Partition B)."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--rebuild-indexes", action="store_true")
    parser.add_argument("--use-hf-models", action="store_true")
    args = parser.parse_args()

    set_global_seed(args.seed)
    hw_profile = detect_hardware_profile()
    b1_cfg = load_yaml(PROJECT_ROOT / "configs/b1_text_rag.yaml")

    chunks_path = PROJECT_ROOT / "data/processed_chunks/hardware_chunks_v1.jsonl"
    chunks = _load_jsonl(chunks_path)
    chunks_by_doc_id = {str(c["doc_id"]): c for c in chunks}

    val_router = _load_jsonl(PROJECT_ROOT / "data/train_val_router/val_router.jsonl")
    train_router = _load_jsonl(PROJECT_ROOT / "data/train_val_router/train_router.jsonl")

    val_queries = build_partition_b_validation_queries(
        chunks_by_doc_id, val_router, train_router, seed=args.seed
    )
    val_queries_path = PROJECT_ROOT / "data/train_val_router/val_retrieval_queries.jsonl"
    val_queries_path.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in val_queries) + "\n",
        encoding="utf-8",
    )

    qdrant_dir = PROJECT_ROOT / "data/qdrant_local"
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    bm25_path = qdrant_dir / "bm25_index_v1.pkl"
    dense_path = qdrant_dir / "dense_index_v1.npz"

    tokenizer = HardwareVietnameseTokenizer()
    if args.rebuild_indexes or not bm25_path.exists():
        bm25_index = BM25OkapiIndex().fit(chunks, tokenizer=tokenizer)
        bm25_index.save(bm25_path)
    else:
        bm25_index = BM25OkapiIndex.load(bm25_path)

    dense_backend = "bge_m3_qdrant" if args.use_hf_models else "gpu_hybrid_biencoder"
    if args.rebuild_indexes or not dense_path.exists():
        dense_retriever = DenseVectorRetriever(
            backend=dense_backend,
            embedding_model=str(hw_profile["retrieval"]["embedding_model"]),
            device=hw_profile["retrieval"].get("embedding_device"),
        ).fit(chunks)
        dense_retriever.save(dense_path)
    else:
        dense_retriever = DenseVectorRetriever.load(
            dense_path, device=hw_profile["retrieval"].get("embedding_device")
        )

    reranker = VietnameseReranker(
        model_name=str(hw_profile["retrieval"]["reranker_model"]),
        backend="cross_encoder" if args.use_hf_models else "technical_cross_interaction",
        device=hw_profile["retrieval"].get("reranker_device"),
    )
    retriever = HybridRetriever(
        bm25_index=bm25_index,
        dense_retriever=dense_retriever,
        reranker=reranker,
        tokenizer=tokenizer,
        bm25_top_k=int(b1_cfg["retrieval"]["bm25_top_k"]),
        dense_top_k=int(b1_cfg["retrieval"]["dense_top_k"]),
        rrf_k=int(b1_cfg["retrieval"]["rrf_k"]),
        w_bm25=float(b1_cfg["retrieval"]["rrf_weights"]["bm25"]),
        w_dense=float(b1_cfg["retrieval"]["rrf_weights"]["dense"]),
        rerank_top_n=int(b1_cfg["retrieval"]["rerank_top_n"]),
    )

    print(
        f"[WP3.2] Indexed {len(chunks)} chunks | tokenizer={tokenizer.backend} | "
        f"dense_backend={dense_retriever.backend} ({dense_retriever.device}) | "
        f"validation_queries={len(val_queries)}"
    )

    stage_comparisons = {
        "bm25_only": evaluate_retrieval_mode(retriever, val_queries, mode="bm25", top_k=10),
        "dense_only": evaluate_retrieval_mode(retriever, val_queries, mode="dense", top_k=10),
        "hybrid_rrf_0.5_0.5": evaluate_retrieval_mode(
            retriever, val_queries, mode="hybrid_rrf", top_k=10, w_bm25=0.5, w_dense=0.5
        ),
        "hybrid_rrf_rerank_0.5_0.5": evaluate_retrieval_mode(
            retriever, val_queries, mode="hybrid_rerank", top_k=10, w_bm25=0.5, w_dense=0.5
        ),
    }

    weight_grid = [(0.7, 0.3), (0.6, 0.4), (0.5, 0.5), (0.4, 0.6), (0.3, 0.7)]
    grid_results_rrf: list[dict[str, Any]] = []
    grid_results_rerank: list[dict[str, Any]] = []
    for wb, wd in weight_grid:
        grid_results_rrf.append(
            evaluate_retrieval_mode(
                retriever, val_queries, mode="hybrid_rrf", top_k=10, w_bm25=wb, w_dense=wd
            )
        )
        grid_results_rerank.append(
            evaluate_retrieval_mode(
                retriever, val_queries, mode="hybrid_rerank", top_k=10, w_bm25=wb, w_dense=wd
            )
        )

    best_rrf = max(
        grid_results_rrf,
        key=lambda x: (x["overall"]["mrr@10"], x["overall"]["recall@4"], x["overall"]["recall@10"]),
    )
    best_rerank = max(
        grid_results_rerank,
        key=lambda x: (x["overall"]["mrr@10"], x["overall"]["recall@4"], x["overall"]["recall@10"]),
    )

    out_dir = PROJECT_ROOT / "experiments/WP3_2_retrieval_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": args.seed,
        "hardware_profile": hw_profile.get("profile_name"),
        "tokenizer_backend": tokenizer.backend,
        "dense_backend": dense_retriever.backend,
        "dense_device": dense_retriever.device,
        "reranker_backend": reranker.backend,
        "corpus_chunks": len(chunks),
        "validation_queries_count": len(val_queries),
        "strict_disjoint_from_test_gold": True,
        "frozen_index_files": {
            "bm25_index": str(bm25_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "dense_index": str(dense_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
        "stage_comparisons": stage_comparisons,
        "rrf_weight_grid_no_rerank": grid_results_rrf,
        "rrf_weight_grid_with_rerank": grid_results_rerank,
        "best_rrf_weights": {
            "w_bm25": best_rrf["w_bm25"],
            "w_dense": best_rrf["w_dense"],
            "mrr@10": best_rrf["overall"]["mrr@10"],
            "recall@4": best_rrf["overall"]["recall@4"],
            "recall@10": best_rrf["overall"]["recall@10"],
        },
        "best_reranked_weights": {
            "w_bm25": best_rerank["w_bm25"],
            "w_dense": best_rerank["w_dense"],
            "mrr@10": best_rerank["overall"]["mrr@10"],
            "recall@4": best_rerank["overall"]["recall@4"],
            "recall@10": best_rerank["overall"]["recall@10"],
        },
    }
    report_path = out_dir / "retrieval_grid_search.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, res in stage_comparisons.items():
        ov = res["overall"]
        print(
            f"  - {name:26s} | R@1={ov['recall@1']:.4f} | R@4={ov['recall@4']:.4f} | "
            f"R@5={ov['recall@5']:.4f} | R@10={ov['recall@10']:.4f} | "
            f"MRR@10={ov['mrr@10']:.4f} | {res['mean_t_retrieval_ms']:.2f} ms"
        )
    print(f"[WP3.2] Saved grid search results -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
