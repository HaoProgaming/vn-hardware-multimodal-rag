import json
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.app import gpu_image_search
from src.app.smart_advisor import ConversationMemory, SmartHardwareAdvisor


class TestGpuReferenceSearch(unittest.TestCase):
    @unittest.skipUnless(find_spec("fastapi") and find_spec("multipart"), "FastAPI upload dependencies are optional")
    def test_fastapi_rejects_invalid_image_without_disclosing_local_paths(self):
        from fastapi.testclient import TestClient
        from starlette.datastructures import UploadFile
        from src.app.api import create_app

        close_upload = UploadFile.close
        closed = []

        async def track_close(upload):
            await close_upload(upload)
            closed.append(upload.file.closed)

        with patch.object(UploadFile, "close", track_close):
            with TestClient(create_app(preload_on_startup=False)) as client:
                response = client.post("/api/v1/chat", files={"image": ("bad.jpg", b"invalid JPEG", "image/jpeg")})
        self.assertEqual(response.status_code, 422)
        self.assertIn("JPEG hoặc PNG", response.json()["error"])
        self.assertNotIn("chat_img_", response.json()["error"])
        self.assertEqual(closed, [True])

    def test_technical_image_followup_rewrites_but_price_uses_photo_offers(self):
        memory = ConversationMemory()
        state = memory.get_state("image-session")
        state.latest_image = {"label": "Sparkle Arc B580", "offers": []}
        power_query = "Cái trong ảnh dùng nguồn 650W đủ không?"
        self.assertEqual(memory.rewrite_query_if_needed("image-session", power_query),
                         (power_query + " (Sparkle Arc B580)", True))
        price_query = "Cái trong ảnh giá bao nhiêu?"
        self.assertEqual(memory.rewrite_query_if_needed("image-session", price_query), (price_query, False))
        state.latest_image = {}
        self.assertEqual(memory.rewrite_query_if_needed("image-session", power_query), (power_query, False))

    def test_shared_stock_photo_keeps_distinct_variants_and_stale_index_is_ignored(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "manifest.jsonl"
            manifest.write_bytes(b"original")
            index = root / gpu_image_search.INDEX_NAME
            photos = [[
                {"model_key": name, "product_name": name, "series": name, "source_url": "https://example.com"}
                for name in ("RTX 4060", "RTX 4060 TI")
            ]]
            vector = np.eye(1, 384)
            np.savez(index, vectors=vector, metadata=json.dumps(dict(
                version=gpu_image_search.INDEX_VERSION, manifest=sha256(b"original").hexdigest(), photos=photos,
            )))
            embedding = Mock(return_value=vector)
            with patch.multiple(gpu_image_search, encoder=Mock(), prepare=Mock(), embed=embedding):
                def find(series):
                    return gpu_image_search.search(root / "image", index, manifest, root, series=series)

                self.assertEqual(len(find(set())), 2)
                self.assertEqual([item["product_name"] for item in find({"RTX 4060 TI"})], ["RTX 4060 TI"])
                weak = np.zeros_like(vector)
                weak[0, :2] = [0.65, np.sqrt(1 - 0.65 ** 2)]
                embedding.return_value = weak
                self.assertEqual(find(set()), [])
                manifest.write_bytes(b"replaced manifest")
                self.assertEqual(find(set()), [])

    def test_reference_does_not_turn_into_sku_or_price(self):
        advisor = SmartHardwareAdvisor.__new__(SmartHardwareAdvisor)
        advisor.memory = Mock()
        advisor.catalog = SimpleNamespace(by_sku={})
        result = {
            "route_state": "VISUAL_REQUIRED", "gpu_reference_checked": True,
            "gpu_reference_candidates": [{"product_name": "ASUS Dual RTX 4060 Ti"}],
            "answer": "unverified price", "detected_visual_sku": "guessed",
        }
        advisor.postprocess_multimodal_result("Card gi?", "test", result)
        self.assertIsNone(result["detected_visual_sku"])
        self.assertIn("ASUS Dual RTX 4060 Ti", result["answer"])
        self.assertIn("GPU-Z", result["answer"])
        self.assertNotIn("unverified price", result["answer"])

    def test_partial_gpu_label_preserves_reference_candidates(self):
        advisor = SmartHardwareAdvisor.__new__(SmartHardwareAdvisor)
        advisor.memory = Mock()
        retail = Mock()
        retail.lookup.return_value = []
        advisor.catalog = SimpleNamespace(by_sku={}, retail_prices=retail)
        result = {
            "route_state": "VISUAL_REQUIRED", "gpu_reference_checked": True,
            "gpu_ocr_text": "VENTUS 3X GEFORCE 5080",
            "gpu_reference_candidates": [{"product_name": "MSI RTX 5080 Ventus 3X"}],
        }
        advisor.postprocess_multimodal_result("Card gi?", "test", result)
        self.assertIn("MSI RTX 5080 Ventus 3X", result["answer"])
        self.assertIn("GPU-Z", result["answer"])
        self.assertIsNone(result["detected_visual_sku"])

    def test_exact_ocr_sku_takes_priority_over_series(self):
        advisor = SmartHardwareAdvisor.__new__(SmartHardwareAdvisor)
        advisor.memory = Mock()
        product = SimpleNamespace(sku="DUAL-RTX4060-O8G", product_name="ASUS Dual RTX 4060 OC",
                                  gpu_series="RTX 4060", category="GPU", brand="ASUS",
                                  key_summary=lambda: "8 GB")
        retail = Mock()
        retail.lookup.return_value = []
        advisor.catalog = SimpleNamespace(by_sku={product.sku.lower(): product}, retail_prices=retail)
        result = {"route_state": "VISUAL_REQUIRED", "gpu_reference_checked": True,
                  "gpu_ocr_text": "GeForce RTX 4060 DUAL-RTX4060-O8G"}
        advisor.postprocess_multimodal_result("RTX 4060 Ti?", "test", result)
        self.assertEqual(result["detected_visual_sku"], product.sku)
        self.assertIn(product.sku, result["answer"])
        self.assertEqual(retail.lookup.call_args.kwargs["sku"], product.sku)
