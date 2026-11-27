"""Tests covering Weeks 13-16 deliverables (WP7.1 Web App, API, Standalone Server & Thesis Docs)."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path
from urllib import request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.service import MultimodalAssistantService, TelemetryStore  # noqa: E402
from src.app.standalone_server import create_standalone_server  # noqa: E402


class TestTelemetryAndService(unittest.TestCase):
    def test_telemetry_store_summary(self) -> None:
        store = TelemetryStore(max_history=10, log_path=None)
        store.record(
            {
                "route_state": "TEXT_ONLY",
                "latency_vram": {"t_router_ms": 1.2, "t_vqe_ms": 0.0, "t_retrieval_ms": 6.4, "t_gen_ms": 0.1, "t_total_ms": 7.7, "peak_vram_gb": 0.0},
            }
        )
        store.record(
            {
                "route_state": "VISUAL_REQUIRED",
                "latency_vram": {"t_router_ms": 2.4, "t_vqe_ms": 12.0, "t_retrieval_ms": 8.0, "t_gen_ms": 0.2, "t_total_ms": 22.6, "peak_vram_gb": 0.1},
            }
        )
        s = store.summary()
        self.assertEqual(s["total_requests"], 2)
        self.assertEqual(s["route_counts"]["TEXT_ONLY"], 1)
        self.assertEqual(s["route_counts"]["VISUAL_REQUIRED"], 1)
        self.assertAlmostEqual(s["max_peak_vram_gb"], 0.1)

    def test_service_chat_text_and_visual(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None)
        try:
            health = svc.health()
            self.assertEqual(health["status"], "ok")
            self.assertGreaterEqual(health["indexed_chunks"], 1650)

            res_txt = svc.chat(query_text="ROG-OC-RTX5090-32GB tiêu thụ TDP bao nhiêu W?", system_variant="P")
            self.assertEqual(res_txt["route_state"], "TEXT_ONLY")
            self.assertIn("575W", res_txt["answer"])
            self.assertGreaterEqual(len(res_txt["citations"]), 1)

            img_path = PROJECT_ROOT / "data/train_val_router/images/vis_sharp_015.png"
            res_vis = svc.chat(
                query_text="Card đồ họa trong ảnh này dùng giao tiếp gì?",
                image_bytes=img_path.read_bytes(),
                image_filename="vis_sharp_015.png",
                system_variant="P",
            )
            self.assertEqual(res_vis["route_state"], "VISUAL_REQUIRED")
            self.assertEqual(svc.telemetry()["total_requests"], 2)
        finally:
            svc.close()


class TestStandaloneHttpSmoke(unittest.TestCase):
    def test_http_endpoints_end_to_end(self) -> None:
        server, service = create_standalone_server(host="127.0.0.1", port=0, mode="local_verify")
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with request.urlopen(f"http://127.0.0.1:{port}/") as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("VN Hardware Multimodal RAG", html)

            with request.urlopen(f"http://127.0.0.1:{port}/api/v1/health") as resp:
                h = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(h["status"], "ok")

            req_body = json.dumps(
                {"query_text": "ROG-OC-RTX5090-32GB công suất bao nhiêu W?", "system_variant": "P"}
            ).encode("utf-8")
            req = request.Request(
                f"http://127.0.0.1:{port}/api/v1/chat",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                chat_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(chat_res["route_state"], "TEXT_ONLY")
                self.assertIn("575W", chat_res["answer"])

            with request.urlopen(f"http://127.0.0.1:{port}/api/v1/telemetry") as resp:
                tel = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(tel["total_requests"], 1)
        finally:
            server.shutdown()
            server.server_close()
            service.close()


class TestPackagingAndThesisChapters(unittest.TestCase):
    def test_thesis_chapters_defense_and_requirements(self) -> None:
        self.assertTrue((PROJECT_ROOT / "requirements.txt").is_file())
        self.assertTrue((PROJECT_ROOT / "docs/defense_slide_outline_15min.md").is_file())
        for fn in (
            "chuong_1_tong_quan.md",
            "chuong_2_co_so_ly_thuyet.md",
            "chuong_3_du_lieu_va_kien_truc.md",
            "chuong_4_thuc_nghiem_va_ket_qua.md",
            "chuong_5_thao_luan_va_ket_luan.md",
        ):
            p = PROJECT_ROOT / "docs/thesis_report" / fn
            self.assertTrue(p.is_file() and p.stat().st_size > 500, f"Missing thesis chapter: {fn}")


if __name__ == "__main__":
    unittest.main()
