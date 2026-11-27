"""Bộ kiểm thử đơn vị (Unit Tests) cho các module nền tảng Tuần 1 & Tuần 2."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.engine_factory import (
    EngineFactory,
    LocalTransformers4BitEngine,
    RemoteVLLMEngine,
    parse_vqe_json,
)
from src.retrieval.spec_chunker import SpecAwareChunker, process_spec_file
from src.retrieval.vn_tokenizer import HardwareVietnameseTokenizer
from src.router.visobert_router import AdaptiveMultimodalRouter, RouteState
from src.utils.hardware import detect_hardware_profile
from src.utils.reproducibility import (
    compute_sha256,
    set_global_seed,
    verify_frozen_test_set,
)


class TestWeek1And2Foundation(unittest.TestCase):
    def test_reproducibility_sha256_and_freeze_verification(self) -> None:
        self.assertEqual(set_global_seed(42), 42)
        with TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            test_file = tmp / "test_gold_v1.jsonl"
            chk_file = tmp / "checksums.sha256"
            test_file.write_text('{"query_id": "Q1"}\n', encoding="utf-8")

            digest = compute_sha256(test_file)
            chk_file.write_text(f"{digest}  test_gold_v1.jsonl\n", encoding="utf-8")
            self.assertTrue(verify_frozen_test_set(test_file, chk_file))

            # Sửa nội dung test file phải báo lỗi vi phạm toàn vẹn
            test_file.write_text('{"query_id": "Q1_tampered"}\n', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_frozen_test_set(test_file, chk_file)

    def test_dual_hardware_profiles_and_engine_factory(self) -> None:
        local_prof = detect_hardware_profile(preferred_profile="local_rtx3050_4gb")
        remote_prof = detect_hardware_profile(preferred_profile="remote_rtx3090_24gb")

        self.assertEqual(local_prof["profile_name"], "local_rtx3050_4gb")
        self.assertTrue(local_prof["inference"]["sequential_offload"])
        self.assertEqual(remote_prof["profile_name"], "remote_rtx3090_24gb")
        self.assertEqual(remote_prof["inference"]["backend"], "vllm")

        local_eng = EngineFactory.create(local_prof, "vqe_vlm")
        remote_eng = EngineFactory.create(remote_prof, "grounded_vlm")
        self.assertIsInstance(local_eng, LocalTransformers4BitEngine)
        self.assertIsInstance(remote_eng, RemoteVLLMEngine)
        self.assertEqual(remote_eng.model_name, "Qwen/Qwen2.5-VL-7B-Instruct")

    def test_vqe_json_parser(self) -> None:
        raw = '```json\n{"component_type": "GPU", "brand": "ASUS", "model_code": "DUAL-RTX4070S-O12G"}\n```'
        parsed = parse_vqe_json(raw)
        self.assertEqual(parsed["model_code"], "DUAL-RTX4070S-O12G")

    def test_router_three_states(self) -> None:
        router = AdaptiveMultimodalRouter(blur_threshold=80.0)
        self.assertEqual(router.route("Nguồn 750W đủ chạy RTX 4070 không?").state, RouteState.TEXT_ONLY)

        with TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            sharp_path = tmp / "sharp.png"
            blur_path = tmp / "blur.png"

            sharp = Image.new("RGB", (200, 200), (255, 255, 255))
            draw = ImageDraw.Draw(sharp)
            for x in range(10, 180, 20):
                draw.rectangle([x, x, x + 10, x + 10], outline=(0, 0, 0), width=2)
            sharp.save(sharp_path)

            blur = Image.new("RGB", (200, 200), (100, 100, 100))
            blur.save(blur_path)

            self.assertEqual(
                router.route("Cổng này dùng cáp gì?", sharp_path).state,
                RouteState.VISUAL_REQUIRED,
            )
            self.assertEqual(
                router.route("Cổng này dùng cáp gì?", blur_path).state,
                RouteState.BLURRY_OR_IRRELEVANT,
            )

    def test_vn_tokenizer_preserves_skus(self) -> None:
        tok = HardwareVietnameseTokenizer(use_vncorenlp=False)
        tokens = tok.tokenize(
            "Card DUAL-RTX4070S-O12G cần cáp 12VHPWR, PCIe 4.0, 2 đầu 8-pin và mainboard LGA1700."
        )
        self.assertIn("dual-rtx4070s-o12g", tokens)
        self.assertIn("12vhpwr", tokens)
        self.assertIn("8-pin", tokens)
        self.assertIn("lga1700", tokens)
        self.assertNotIn("-", tokens)

    def test_spec_chunker_splits_oversized_markdown_table_with_headers(self) -> None:
        rows = "\n".join(
            [f"| Thông số mục {i} | Giá trị kỹ thuật chi tiết chuẩn RTX-4070-SUPER dòng thứ {i} |" for i in range(45)]
        )
        doc = {
            "doc_id": "TEST_BIG_TABLE",
            "product_name": "Card đồ họa Test Pro 16GB",
            "sku": "TEST-PRO-16G",
            "category": "GPU",
            "brand": "TestBrand",
            "source_url": "https://example.com",
            "retrieved_at": "2026-11-27",
            "sections": [
                {
                    "section_name": "Bảng thông số chi tiết",
                    "content": "| Hạng mục | Giá trị |\n| --- | --- |\n" + rows,
                }
            ],
        }
        chunker = SpecAwareChunker(target_tokens=300, max_tokens=400)
        chunks = chunker.chunk_document(doc)
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertTrue(
                ch.text.startswith("[SẢN PHẨM: Card đồ họa Test Pro 16GB | NHÓM: Bảng thông số chi tiết]")
            )
            self.assertIn("| Hạng mục | Giá trị |", ch.text)
            self.assertLessEqual(ch.token_count, 400)

    def test_sample_specs_chunking_output(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "chunks.jsonl"
            chunks = process_spec_file(
                PROJECT_ROOT / "data" / "raw_specs" / "sample_hardware_specs.json",
                out_file,
            )
            self.assertGreaterEqual(len(chunks), 6)
            lines = out_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), len(chunks))
            first = json.loads(lines[0])
            self.assertIn("dual-rtx4070s-o12g", first["bm25_tokens"])


if __name__ == "__main__":
    unittest.main()
