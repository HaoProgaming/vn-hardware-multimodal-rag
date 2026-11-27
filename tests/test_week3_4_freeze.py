"""Bộ kiểm thử toàn diện cho Tuần 3–4 (WP2.3 Gold Test Set Đóng băng SHA-256 & WP2.4 Router Train/Val)."""

from __future__ import annotations

import json
import os
import sys
import unittest
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_and_freeze_testset import validate_testset_file
from src.router.blur_detector import compute_laplacian_variance
from src.utils.reproducibility import verify_frozen_test_set


class TestWeek3And4Freeze(unittest.TestCase):
    def test_gold_testset_400_samples_and_t2_cross_modal_isolation(self) -> None:
        corpus_path = PROJECT_ROOT / "data" / "raw_specs" / "hardware_specs_corpus.jsonl"
        test_path = PROJECT_ROOT / "data" / "test_gold_frozen" / "test_gold_v1.jsonl"
        chk_path = PROJECT_ROOT / "data" / "test_gold_frozen" / "checksums.sha256"

        self.assertTrue(test_path.is_file())
        self.assertTrue(chk_path.is_file())

        # 1. Xác thực toàn vẹn SHA-256 & quyền chỉ đọc (chmod 444 / ReadOnly)
        self.assertTrue(verify_frozen_test_set(test_path, chk_path))
        self.assertFalse(os.access(test_path, os.W_OK), "test_gold_v1.jsonl phải ở chế độ chỉ đọc (chmod 444)!")
        self.assertFalse(os.access(chk_path, os.W_OK), "checksums.sha256 phải ở chế độ chỉ đọc (chmod 444)!")

        # 2. Kiểm định schema & ánh xạ doc_id + ảnh
        report = validate_testset_file(test_path, corpus_path)
        self.assertTrue(report["valid"], f"Lỗi kiểm định: {report['errors']}")
        self.assertEqual(report["total_samples"], 400)
        self.assertEqual(report["scenario_counts"], {"T1": 150, "T2": 150, "T3": 100})

        corpus_by_id = {
            json.loads(ln)["doc_id"]: json.loads(ln)
            for ln in corpus_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        rows = [
            json.loads(ln)
            for ln in test_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

        # 3. Kiểm tra 150 mẫu T2 không rò rỉ SKU trong câu hỏi văn bản và ảnh đạt chuẩn Qwen2.5-VL
        t2_rows = [r for r in rows if r["Scenario_Group"] == "T2"]
        self.assertEqual(len(t2_rows), 150)
        for idx, rec in enumerate(t2_rows):
            gt_doc = corpus_by_id[rec["Ground_Truth_Doc_IDs"][0]]
            sku = gt_doc["sku"].lower()
            self.assertNotIn(sku, rec["User_Query_Text"].lower())

            img_abs = PROJECT_ROOT / rec["Image_Path"]
            self.assertTrue(img_abs.is_file())
            if idx % 15 == 0:
                with Image.open(img_abs) as img:
                    self.assertEqual(img.mode, "RGB")
                    self.assertEqual(len(img.getexif()), 0)
                    self.assertEqual(img.width % 28, 0)
                    self.assertEqual(img.height % 28, 0)
                blur_score = compute_laplacian_variance(img_abs)
                self.assertGreaterEqual(blur_score, 80.0)

        # 4. Kiểm tra nhóm T3 gồm 50 T3a (không doc_id) + 50 T3b (có ảnh mâu thuẫn)
        t3_rows = [r for r in rows if r["Scenario_Group"] == "T3"]
        self.assertEqual(sum(1 for r in t3_rows if r["Image_Path"] is None), 50)
        self.assertEqual(sum(1 for r in t3_rows if r["Image_Path"] is not None), 50)

    def test_router_train_val_zero_data_leakage(self) -> None:
        test_path = PROJECT_ROOT / "data" / "test_gold_frozen" / "test_gold_v1.jsonl"
        train_path = PROJECT_ROOT / "data" / "train_val_router" / "train_router.jsonl"
        val_path = PROJECT_ROOT / "data" / "train_val_router" / "val_router.jsonl"

        self.assertTrue(train_path.is_file())
        self.assertTrue(val_path.is_file())

        test_rows = [json.loads(ln) for ln in test_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        val_rows = [json.loads(ln) for ln in val_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        self.assertEqual(len(train_rows), 900)
        self.assertEqual(len(val_rows), 225)
        self.assertEqual(
            dict(Counter(r["label"] for r in train_rows)),
            {"TEXT_ONLY": 300, "VISUAL_REQUIRED": 300, "BLURRY_OR_IRRELEVANT": 300},
        )
        self.assertEqual(
            dict(Counter(r["label"] for r in val_rows)),
            {"TEXT_ONLY": 75, "VISUAL_REQUIRED": 75, "BLURRY_OR_IRRELEVANT": 75},
        )

        # Không giao nhau bất kỳ doc_id hay câu hỏi nào với Test Set
        test_doc_ids = {doc_id for r in test_rows for doc_id in r["Ground_Truth_Doc_IDs"]}
        router_doc_ids = {
            r["source_doc_id"] for r in (train_rows + val_rows) if r["source_doc_id"] is not None
        }
        self.assertEqual(len(test_doc_ids & router_doc_ids), 0, "Rò rỉ doc_id giữa Test Set và Router Train/Val!")

        test_queries = {r["User_Query_Text"] for r in test_rows}
        router_queries = {r["user_query_text"] for r in (train_rows + val_rows)}
        self.assertEqual(len(test_queries & router_queries), 0)

        # Kiểm tra độ mờ ảnh BLURRY_OR_IRRELEVANT vs VISUAL_REQUIRED
        vis_sample = next(r for r in val_rows if r["label"] == "VISUAL_REQUIRED")
        blur_sample = next(r for r in val_rows if r["label"] == "BLURRY_OR_IRRELEVANT")
        self.assertGreaterEqual(compute_laplacian_variance(PROJECT_ROOT / vis_sample["image_path"]), 80.0)
        self.assertLess(compute_laplacian_variance(PROJECT_ROOT / blur_sample["image_path"]), 80.0)


if __name__ == "__main__":
    unittest.main()
