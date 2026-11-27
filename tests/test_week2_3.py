"""Bộ kiểm thử đơn vị (Unit Tests) cho các hạng mục Tuần 2 & Tuần 3 (WP2.1, WP2.2, WP2.3)."""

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

from scripts.validate_and_freeze_testset import load_corpus_doc_ids, validate_test_records
from src.retrieval.html_spec_parser import parse_html_spec
from src.retrieval.image_preprocessor import preprocess_hardware_image
from src.retrieval.spec_chunker import SpecAwareChunker
from src.retrieval.vn_tokenizer import HardwareVietnameseTokenizer


class TestWeek2And3Pipeline(unittest.TestCase):
    def test_vncorenlp_jvm_activation_and_sku_preservation(self) -> None:
        tok = HardwareVietnameseTokenizer(use_vncorenlp=True)
        self.assertEqual(tok.backend, "py_vncorenlp")
        tokens = tok.tokenize(
            "Card đồ họa ASUS ROG RTX 5090 dùng 32GB GDDR7, Bus 512-bit, cáp 12V-2x6, RAM CUDIMM trên socket sTR5 và Jetson 67 TOPS."
        )
        # VnCoreNLP tách từ ghép tiếng Việt bằng '_' nhưng phải giữ nguyên mã kỹ thuật
        self.assertIn("đồ_hoạ", tokens)
        self.assertIn("gddr7", tokens)
        self.assertIn("512-bit", tokens)
        self.assertIn("12v-2x6", tokens)
        self.assertIn("cudimm", tokens)
        self.assertIn("str5", tokens)
        self.assertIn("67_tops", tokens)
        self.assertTrue(all("xhw" not in t for t in tokens))

    def test_html_spec_parser_with_beautifulsoup_and_pandas(self) -> None:
        html = """
        <html>
          <head><style>.nav{display:none}</style><script>console.log(1)</script></head>
          <body>
            <nav>Menu trang chủ</nav>
            <h2>Thông số nguồn &amp; kích thước</h2>
            <table>
              <thead><tr><th>Thông số</th><th>Giá trị</th></tr></thead>
              <tbody>
                <tr><td>Mã hiệu (SKU)</td><td>DUAL-RTX4070S-O12G</td></tr>
                <tr><td>Đầu nguồn phụ</td><td>1 x 16-pin (12VHPWR)</td></tr>
                <tr><td>Chiều dài</td><td>267.01 mm</td></tr>
              </tbody>
            </table>
          </body>
        </html>
        """
        doc = parse_html_spec(
            html_content=html,
            doc_id="HTML_TEST_GPU",
            product_name="ASUS DUAL RTX 4070 SUPER",
            sku="DUAL-RTX4070S-O12G",
            category="GPU",
            brand="ASUS",
            source_url="https://www.asus.com/test",
            retrieved_at="2026-11-27",
        )
        self.assertEqual(len(doc["sections"]), 1)
        self.assertIn("| Thông số | Giá trị |", doc["sections"][0]["content"])
        self.assertIn("DUAL-RTX4070S-O12G", doc["sections"][0]["content"])

        chunker = SpecAwareChunker(tokenizer=HardwareVietnameseTokenizer(use_vncorenlp=False))
        chunks = chunker.chunk_document(doc)
        self.assertEqual(len(chunks), 1)
        self.assertTrue(chunks[0].text.startswith("[SẢN PHẨM: ASUS DUAL RTX 4070 SUPER | NHÓM:"))
        self.assertIn("dual-rtx4070s-o12g", chunks[0].bm25_tokens)

    def test_image_preprocessor_strips_exif_and_aligns_28_patch(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            src_img_path = tmp / "with_exif.jpg"
            out_img_path = tmp / "clean.jpg"

            img = Image.new("RGBA", (1200, 900), (245, 245, 245, 255))
            draw = ImageDraw.Draw(img)
            for x in range(40, 1100, 80):
                draw.rectangle([x, 100, x + 40, 800], outline=(10, 10, 10, 255), width=4)

            exif = img.getexif()
            exif[271] = "CameraPhoneSecretBrand"
            exif[306] = "2026:11:27 16:00:00"
            img.convert("RGB").save(src_img_path, format="JPEG", exif=exif)

            res = preprocess_hardware_image(
                src_img_path,
                output_path=out_img_path,
                min_size=224,
                max_pixels=401408,
            )
            self.assertTrue(res.exif_stripped)
            self.assertEqual(res.color_mode, "RGB")
            w, h = res.processed_size
            self.assertEqual(w % 28, 0)
            self.assertEqual(h % 28, 0)
            self.assertLessEqual(w * h, 401408)
            self.assertFalse(res.is_blurry)

            with Image.open(out_img_path) as clean_loaded:
                self.assertEqual(clean_loaded.mode, "RGB")
                self.assertEqual(len(clean_loaded.getexif()), 0)

    def test_official_corpus_1650_documents_and_2025_2026_coverage(self) -> None:
        corpus_path = PROJECT_ROOT / "data" / "raw_specs" / "hardware_specs_corpus.jsonl"
        chunks_path = PROJECT_ROOT / "data" / "processed_chunks" / "hardware_chunks_v1.jsonl"
        stats_path = PROJECT_ROOT / "data" / "processed_chunks" / "chunking_stats.json"

        self.assertTrue(corpus_path.is_file())
        self.assertTrue(chunks_path.is_file())
        self.assertTrue(stats_path.is_file())

        corpus_lines = [ln for ln in corpus_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(corpus_lines), 1650)

        docs = [json.loads(ln) for ln in corpus_lines]
        self.assertEqual(len({d["doc_id"] for d in docs}), 1650)
        self.assertEqual(len({d["sku"] for d in docs}), 1650)
        self.assertEqual(
            set(d["category"] for d in docs),
            {"GPU", "CPU", "Mainboard", "RAM", "PSU", "Cooling", "Case", "Storage", "IoT"},
        )

        # Kiểm chứng sự hiện diện của các thế hệ phần cứng mới nhất 2025-2026
        all_names = " | ".join(d["product_name"] for d in docs)
        for latest_kw in (
            "RTX 5090",
            "RTX 5070 Ti",
            "Radeon RX 9070 XT",
            "Arc B580",
            "Ryzen 9 9950X3D",
            "Core Ultra 9 285K",
            "Z890",
            "X870E",
            "CUDIMM",
            "Samsung 9100 PRO",
            "WD_BLACK SN8100",
            "Jetson Orin Nano Super",
            "ESP32-C5",
            "Raspberry Pi 5 (16GB RAM)",
        ):
            self.assertIn(latest_kw, all_names, f"Thiếu linh kiện mới nhất: {latest_kw}")

        chunk_lines = [ln for ln in chunks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(chunk_lines), 1650)
        for ln in chunk_lines:
            ch = json.loads(ln)
            self.assertTrue(ch["text"].startswith("[SẢN PHẨM: "))
            self.assertIn("| NHÓM:", ch["text"])
            self.assertLessEqual(ch["token_count"], 500)
            self.assertGreater(len(ch["bm25_tokens"]), 20)
            self.assertFalse(any("xhw" in t for t in ch["bm25_tokens"]))

        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(stats["total_docs"], 1650)
        self.assertEqual(stats["tokenizer_backend"], "py_vncorenlp")
        self.assertEqual(stats["header_compliance_rate"], 1.0)

    def test_testset_validator_checks_doc_ids_and_schema(self) -> None:
        corpus_path = PROJECT_ROOT / "data" / "raw_specs" / "hardware_specs_corpus.jsonl"
        valid_ids = load_corpus_doc_ids(corpus_path)
        sample_doc_id = next(iter(valid_ids))

        valid_records = [
            {
                "Query_ID": "GOLD_T1_001",
                "Modality_Type": "text",
                "Scenario_Group": "T1",
                "Image_Path": None,
                "User_Query_Text": "Linh kiện này dùng chuẩn nào?",
                "Ground_Truth_Doc_IDs": [sample_doc_id],
                "Reference_Answer": "Trả lời chuẩn.",
                "Key_Technical_Facts": ["Fact 1"],
            },
            {
                "Query_ID": "GOLD_T3_001",
                "Modality_Type": "text",
                "Scenario_Group": "T3",
                "Image_Path": None,
                "User_Query_Text": "Màn hình OLED ABCXYZ tần số quét bao nhiêu?",
                "Ground_Truth_Doc_IDs": [],
                "Reference_Answer": "Hiện tại kho dữ liệu kỹ thuật chưa có thông tin.",
                "Key_Technical_Facts": ["Từ chối an toàn do ngoài kho dữ liệu"],
            },
        ]
        ok_report = validate_test_records(valid_records, valid_ids)
        self.assertTrue(ok_report["valid"])

        bad_records = [
            {
                "Query_ID": "GOLD_T2_BAD",
                "Modality_Type": "image_text",
                "Scenario_Group": "T2",
                "Image_Path": None,
                "User_Query_Text": "Card này dài bao nhiêu mm?",
                "Ground_Truth_Doc_IDs": ["NON_EXISTENT_DOC_999"],
                "Reference_Answer": "Không có.",
                "Key_Technical_Facts": ["Fact"],
            }
        ]
        bad_report = validate_test_records(bad_records, valid_ids)
        self.assertFalse(bad_report["valid"])
        self.assertGreaterEqual(len(bad_report["errors"]), 2)


if __name__ == "__main__":
    unittest.main()
