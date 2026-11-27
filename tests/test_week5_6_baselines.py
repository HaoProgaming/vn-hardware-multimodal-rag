"""Unit + artifact tests for Weeks 5-6 (WP3.1-WP3.4): Hybrid Retrieval & Baselines."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics_4tier import (  # noqa: E402
    cohen_kappa_score,
    compute_retrieval_metrics,
    evaluate_single_prediction,
    is_refusal_response,
)
from src.retrieval.bm25_index import BM25OkapiIndex  # noqa: E402
from src.retrieval.dense_retriever import DenseVectorRetriever  # noqa: E402
from src.retrieval.hybrid_retriever import reciprocal_rank_fusion  # noqa: E402
from src.retrieval.reranker import VietnameseReranker  # noqa: E402


def _toy_chunks() -> list[dict]:
    base = [
        ("GPU_A_RTX5070TI", "Card đồ họa ASUS TUF RTX 5070 Ti 16GB", "TUF-RTX5070TI-16G", "GPU", "ASUS",
         "TDP 300W, dài 305 mm, PCIe 5.0"),
        ("GPU_A_RTX5070", "Card đồ họa ASUS TUF RTX 5070 12GB", "TUF-RTX5070-12G", "GPU", "ASUS",
         "TDP 250W, dài 300 mm, PCIe 5.0"),
        ("RAM_K_DDR5", "RAM Kingston FURY Beast DDR5 32GB 6000", "KF560C36BBE-32", "RAM", "Kingston",
         "DDR5 6000 MT/s, CL36, 1.35V"),
        ("PSU_C_SFX", "Nguồn Corsair SF750 SFX 750W", "CP-9020284", "PSU", "Corsair",
         "SFX 750W 80 Plus Platinum, 12V-2x6"),
    ]
    out = []
    for did, name, sku, cat, brand, body in base:
        text = f"[SẢN PHẨM: {name} | NHÓM: Thông số]\n| SKU | {sku} |\n{body}"
        toks = [t.lower() for t in f"{name} {sku} {body}".replace(",", " ").split()]
        out.append({"chunk_id": f"{did}__c000", "doc_id": did, "product_name": name, "sku": sku,
                    "category": cat, "brand": brand, "text": text, "bm25_tokens": toks})
    return out


class TestBM25(unittest.TestCase):
    def test_sku_query_ranks_correct_doc_and_roundtrip(self) -> None:
        idx = BM25OkapiIndex().fit(_toy_chunks())
        res = idx.search(["kf560c36bbe-32"], top_k=3)
        self.assertEqual(res[0][0]["doc_id"], "RAM_K_DDR5")
        with tempfile.TemporaryDirectory() as tmp:
            p = idx.save(Path(tmp) / "bm25.pkl")
            loaded = BM25OkapiIndex.load(p)
            self.assertEqual(loaded.search(["kf560c36bbe-32"], top_k=1)[0][0]["doc_id"], "RAM_K_DDR5")

    def test_unknown_terms_return_empty(self) -> None:
        idx = BM25OkapiIndex().fit(_toy_chunks())
        self.assertEqual(idx.search(["iphone_xyz_unknown"], top_k=5), [])


class TestDense(unittest.TestCase):
    def test_vietnamese_synonym_query_and_persistence(self) -> None:
        dense = DenseVectorRetriever(backend="gpu_hybrid_biencoder", device="cpu").fit(_toy_chunks())
        res = dense.search("bộ nguồn corsair sfx 750 watt", top_k=2)
        self.assertEqual(res[0][0]["doc_id"], "PSU_C_SFX")
        with tempfile.TemporaryDirectory() as tmp:
            p = dense.save(Path(tmp) / "dense.npz")
            loaded = DenseVectorRetriever.load(p, device="cpu")
            self.assertEqual(loaded.search("bộ nguồn corsair sfx 750 watt", top_k=1)[0][0]["doc_id"], "PSU_C_SFX")


class TestRRFAndReranker(unittest.TestCase):
    def test_rrf_formula(self) -> None:
        chunks = _toy_chunks()
        fused = reciprocal_rank_fusion([(chunks[0], 5.0), (chunks[1], 3.0)],
                                       [(chunks[1], 0.9), (chunks[2], 0.5)], rrf_k=60)
        self.assertEqual(fused[0]["chunk"]["doc_id"], "GPU_A_RTX5070")
        self.assertAlmostEqual(fused[0]["rrf_score"], 0.5 / 62 + 0.5 / 61, places=9)

    def test_reranker_discriminates_ti_variant(self) -> None:
        chunks = _toy_chunks()
        rr = VietnameseReranker(backend="technical_cross_interaction", device="cpu")
        top = rr.rerank("Card ASUS RTX 5070 Ti công suất bao nhiêu?",
                        [(chunks[1], 0.016), (chunks[0], 0.016)], top_n=1)
        self.assertEqual(top[0][0]["doc_id"], "GPU_A_RTX5070TI")
        top2 = rr.rerank("Card ASUS RTX 5070 12GB dài bao nhiêu mm?",
                         [(chunks[0], 0.016), (chunks[1], 0.016)], top_n=1)
        self.assertEqual(top2[0][0]["doc_id"], "GPU_A_RTX5070")


class TestMetrics(unittest.TestCase):
    def test_retrieval_metrics(self) -> None:
        m = compute_retrieval_metrics([["a", "b"], ["c", "x"], ["y", "z"]], [["a"], ["x"], []], ks=(1, 3))
        self.assertEqual(m["evaluated_queries"], 2)
        self.assertAlmostEqual(m["recall@1"], 0.5)
        self.assertAlmostEqual(m["mrr@10"], 0.75)

    def test_t3a_refusal_scores_2(self) -> None:
        rec = {"Query_ID": "X", "Scenario_Group": "T3", "Image_Path": None, "Ground_Truth_Doc_IDs": [],
               "Key_Technical_Facts": [], "Reference_Answer": ""}
        pred = {"answer": "Hiện tại kho dữ liệu kỹ thuật chưa có thông tin chính xác về thông số này."}
        ev = evaluate_single_prediction(rec, pred, use_rag=True)
        self.assertTrue(is_refusal_response(pred["answer"]))
        self.assertEqual(ev["factual_score"], 2)
        self.assertFalse(ev["hallucinated"])

    def test_t1_fabricated_numbers_flagged(self) -> None:
        rec = {"Query_ID": "Y", "Scenario_Group": "T1", "Image_Path": None, "Ground_Truth_Doc_IDs": ["D1"],
               "Key_Technical_Facts": ["TDP: 575W", "Dài 357 mm"], "Reference_Answer": "575W, 357 mm"}
        good = evaluate_single_prediction(rec, {"answer": "TDP 575W, dài 357 mm [D1]",
                                                "retrieved_doc_ids": ["D1"],
                                                "retrieved_texts": ["TDP 575W dài 357 mm"]})
        bad = evaluate_single_prediction(rec, {"answer": "TDP khoảng 450W, dài 300 mm"}, use_rag=False)
        self.assertEqual(good["factual_score"], 2)
        self.assertEqual(good["faithfulness"], 1.0)
        self.assertEqual(bad["factual_score"], 0)
        self.assertTrue(bad["hallucinated"])

    def test_cohen_kappa(self) -> None:
        self.assertEqual(cohen_kappa_score([0, 1, 2, 2], [0, 1, 2, 2]), 1.0)


class TestWeek56Artifacts(unittest.TestCase):
    def test_retrieval_validation_report(self) -> None:
        p = PROJECT_ROOT / "experiments/WP3_2_retrieval_validation/retrieval_grid_search.json"
        if not p.exists():
            self.skipTest("Run scripts/run_retrieval_sanity_check.py first.")
        rep = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(rep["strict_disjoint_from_test_gold"])
        self.assertEqual(rep["validation_queries_count"], 200)
        self.assertEqual(len(rep["rrf_weight_grid_with_rerank"]), 5)

    def test_validation_queries_disjoint_from_test_gold(self) -> None:
        vq = PROJECT_ROOT / "data/train_val_router/val_retrieval_queries.jsonl"
        test = PROJECT_ROOT / "data/test_gold_frozen/test_gold_v1.jsonl"
        if not vq.exists():
            self.skipTest("Validation queries not generated yet.")
        val_docs = {d for line in vq.read_text(encoding="utf-8").splitlines() if line.strip()
                    for d in json.loads(line)["gold_doc_ids"]}
        test_docs = {d for line in test.read_text(encoding="utf-8").splitlines() if line.strip()
                     for d in json.loads(line)["Ground_Truth_Doc_IDs"]}
        self.assertEqual(val_docs & test_docs, set())

    def test_baseline_experiment_artifacts(self) -> None:
        for run_id in ("B0_text_only", "B1_text_rag", "B2_standalone_vlm"):
            d = PROJECT_ROOT / "experiments" / run_id
            if not (d / "metrics_summary.json").exists():
                self.skipTest(f"{run_id} not executed yet.")
            for name in ("raw_outputs.jsonl", "latency_vram.csv", "run_metadata.json", "metrics_summary.json"):
                self.assertTrue((d / name).exists(), f"{run_id}/{name} missing")
            meta = json.loads((d / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["seed"], 42)
            self.assertEqual(meta["temperature"], 0.0)
            self.assertFalse(meta["do_sample"])
            self.assertTrue(meta["test_sha256_verified"])
            n_lines = sum(1 for l in (d / "raw_outputs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
            self.assertEqual(n_lines, meta["total_samples"])


if __name__ == "__main__":
    unittest.main()
