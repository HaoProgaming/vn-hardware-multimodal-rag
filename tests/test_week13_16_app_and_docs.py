"""Tests covering Weeks 13-16 deliverables (WP7.1 Dual-Web Auth App, Telemetry & Thesis Docs)."""

from __future__ import annotations

import json
import sys
import threading
import unittest
import time
from pathlib import Path
from urllib import error, request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.auth import AdminAuthManager  # noqa: E402
from src.app.pricing import format_vnd, parse_budget_vnd  # noqa: E402
from src.app.service import MultimodalAssistantService, TelemetryStore  # noqa: E402
from src.app.standalone_server import create_standalone_server  # noqa: E402


def _http_call(
    url: str,
    method: str = "GET",
    json_body: dict | None = None,
    cookie: str | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if cookie:
        headers["Cookie"] = cookie
    req = request.Request(url, data=data, headers=headers, method=method)
    try:
        with request.urlopen(req) as resp:
            return resp.status, resp.read(), dict(resp.headers.items())
    except error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers.items())


class TestAdminAuthManager(unittest.TestCase):
    def test_login_verify_and_revoke(self) -> None:
        auth = AdminAuthManager(username="admin", password="Secret@123", secret="fixed-secret")
        self.assertTrue(auth.verify_credentials("admin", "Secret@123"))
        self.assertFalse(auth.verify_credentials("admin", "wrong"))
        self.assertFalse(auth.verify_credentials("other", "Secret@123"))

        ok, code, msg = auth.authenticate_detailed("wronguser", "Secret@123")
        self.assertFalse(ok)
        self.assertEqual(code, "USER_NOT_FOUND")
        self.assertIn("Tài khoản không tồn tại", msg or "")

        ok, code, msg = auth.authenticate_detailed("admin", "badpass")
        self.assertFalse(ok)
        self.assertEqual(code, "INVALID_PASSWORD")
        self.assertIn("Mật khẩu không chính xác", msg or "")

        tok = auth.create_session_token("admin")
        cookie_hdr = f"vnhw_admin_session={tok}"
        self.assertTrue(auth.is_authenticated(cookie_hdr))
        self.assertEqual(auth.get_authenticated_user(cookie_hdr), "admin")

        auth.revoke_cookie(cookie_hdr)
        self.assertFalse(auth.is_authenticated(cookie_hdr))


class TestTelemetryAndService(unittest.TestCase):
    def test_telemetry_store_summary(self) -> None:
        store = TelemetryStore(max_history=10, log_path=None)
        store.record(
            {
                "route_state": "TEXT_ONLY",
                "latency_vram": {
                    "t_router_ms": 1.2,
                    "t_vqe_ms": 0.0,
                    "t_retrieval_ms": 6.4,
                    "t_gen_ms": 0.1,
                    "t_total_ms": 7.7,
                    "peak_vram_gb": 0.0,
                },
            }
        )
        store.record(
            {
                "route_state": "VISUAL_REQUIRED",
                "latency_vram": {
                    "t_router_ms": 2.4,
                    "t_vqe_ms": 12.0,
                    "t_retrieval_ms": 8.0,
                    "t_gen_ms": 0.2,
                    "t_total_ms": 22.6,
                    "peak_vram_gb": 0.1,
                },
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

            res_txt = svc.chat(
                query_text="ROG-OC-RTX5090-32GB tiêu thụ TDP bao nhiêu W?",
                system_variant="P",
            )
            self.assertEqual(res_txt["route_state"], "TEXT_ONLY")
            self.assertIn("575W", res_txt["answer"])
            self.assertGreaterEqual(len(res_txt["citations"]), 1)

            pub_res = svc.public_chat(query_text="ROG-OC-RTX5090-32GB tiêu thụ TDP bao nhiêu W?")
            self.assertNotIn("latency_vram", pub_res)
            self.assertNotIn("route_state", pub_res)

            img_path = PROJECT_ROOT / "data/train_val_router/images/vis_sharp_015.png"
            res_vis = svc.chat(
                query_text="Card đồ họa trong ảnh này dùng giao tiếp gì?",
                image_bytes=img_path.read_bytes(),
                image_filename="vis_sharp_015.png",
                system_variant="P",
            )
            self.assertEqual(res_vis["route_state"], "VISUAL_REQUIRED")
            self.assertEqual(svc.telemetry()["total_requests"], 3)
        finally:
            svc.close()


class TestDualWebHttpSmoke(unittest.TestCase):
    def test_public_chatbot_and_protected_admin_portal_end_to_end(self) -> None:
        server, service, _auth = create_standalone_server(
            host="127.0.0.1",
            port=0,
            mode="local_verify",
            portal="all",
            admin_username="admin",
            admin_password="TestPass@2026",
        )
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            # 1. Web 1 Public UI has Q&A only (no telemetry/peak VRAM technical dashboard clutter)
            st, body, _ = _http_call(f"{base}/")
            self.assertEqual(st, 200)
            pub_html = body.decode("utf-8")
            self.assertIn("Trợ lý Kỹ thuật Phần cứng AI", pub_html)
            self.assertNotIn("Telemetry Dashboard", pub_html)
            self.assertNotIn("Peak VRAM", pub_html)

            # 2. Public health & clean chat do not leak internal telemetry
            st, body, _ = _http_call(f"{base}/api/v1/health")
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(body.decode("utf-8")), {"status": "ok"})

            st, body, _ = _http_call(
                f"{base}/api/v1/chat",
                method="POST",
                json_body={"query_text": "ROG-OC-RTX5090-32GB công suất bao nhiêu W?"},
            )
            self.assertEqual(st, 200)
            chat_res = json.loads(body.decode("utf-8"))
            self.assertIn("575W", chat_res["answer"])
            self.assertIsInstance(chat_res.get("suggestions"), list)
            self.assertNotIn("latency_vram", chat_res)
            self.assertNotIn("route_state", chat_res)

            # 3. Web 2 Admin protected routes MUST reject unauthenticated requests with 401
            for protected_url in (
                f"{base}/api/v1/admin/overview",
                f"{base}/api/v1/telemetry",
                f"{base}/api/v1/admin/figures/fig1_retrieval_validation.png",
            ):
                st, _, _ = _http_call(protected_url)
                self.assertEqual(st, 401, f"Expected 401 for unauthenticated {protected_url}")

            st, _, _ = _http_call(
                f"{base}/api/v1/admin/playground",
                method="POST",
                json_body={"query_text": "test", "system_variant": "P"},
            )
            self.assertEqual(st, 401)

            # 4. Login gate rejects bad credentials with explicit errors & issues cookie on valid credentials
            st, body, _ = _http_call(
                f"{base}/api/v1/admin/login",
                method="POST",
                json_body={"username": "admin", "password": "wrong-password"},
            )
            self.assertEqual(st, 401)
            self.assertIn("Mật khẩu không chính xác", json.loads(body.decode("utf-8"))["error"])

            st, body, _ = _http_call(
                f"{base}/api/v1/admin/login",
                method="POST",
                json_body={"username": "unknown", "password": "TestPass@2026"},
            )
            self.assertEqual(st, 401)
            self.assertIn("Tài khoản không tồn tại", json.loads(body.decode("utf-8"))["error"])

            admin_html = (PROJECT_ROOT / "src/app/static/admin.html").read_text(encoding="utf-8")
            self.assertNotIn(".recall@", admin_html)
            self.assertNotIn(".mrr@", admin_html)

            st, body, hdrs = _http_call(
                f"{base}/api/v1/admin/login",
                method="POST",
                json_body={"username": "admin", "password": "TestPass@2026"},
            )
            self.assertEqual(st, 200)
            self.assertTrue(json.loads(body.decode("utf-8"))["authenticated"])
            set_cookie = hdrs.get("Set-Cookie", "")
            self.assertIn("vnhw_admin_session=", set_cookie)
            session_cookie = set_cookie.split(";", 1)[0]

            # 5. Authenticated requests succeed
            st, body, _ = _http_call(f"{base}/admin")
            self.assertEqual(st, 200)
            self.assertIn("Telemetry &amp; Analytics v2", body.decode("utf-8"))

            st, body, _ = _http_call(f"{base}/api/v1/admin/overview", cookie=session_cookie)
            self.assertEqual(st, 200)
            ov = json.loads(body.decode("utf-8"))
            self.assertEqual(ov["corpus_manifest"]["total_documents"], 1650)
            self.assertTrue(ov["frozen_test_integrity"]["sha256_verified"])

            st, body, _ = _http_call(f"{base}/api/v1/telemetry", cookie=session_cookie)
            self.assertEqual(st, 200)
            self.assertGreaterEqual(json.loads(body.decode("utf-8"))["total_requests"], 1)

            st, body, _ = _http_call(
                f"{base}/api/v1/admin/figures/fig1_retrieval_validation.png",
                cookie=session_cookie,
            )
            self.assertEqual(st, 200)
            self.assertTrue(body.startswith(b"\x89PNG"))

            st, _, _ = _http_call(
                f"{base}/api/v1/admin/figures/not_allowed.png",
                cookie=session_cookie,
            )
            self.assertEqual(st, 404)

            st, body, _ = _http_call(
                f"{base}/api/v1/admin/playground",
                method="POST",
                json_body={"query_text": "ROG-OC-RTX5090-32GB công suất bao nhiêu W?", "system_variant": "P"},
                cookie=session_cookie,
            )
            self.assertEqual(st, 200)
            pg = json.loads(body.decode("utf-8"))
            self.assertEqual(pg["route_state"], "TEXT_ONLY")
            self.assertIn("latency_vram", pg)

            # 6. Logout revokes session
            st, _, _ = _http_call(f"{base}/api/v1/admin/logout", method="POST", cookie=session_cookie)
            self.assertEqual(st, 200)
            st, _, _ = _http_call(f"{base}/api/v1/admin/overview", cookie=session_cookie)
            self.assertEqual(st, 401)
        finally:
            server.shutdown()
            server.server_close()
            service.close()


class TestBeginnerChatRegression(unittest.TestCase):
    def setUp(self) -> None:
        self.service = MultimodalAssistantService(
            mode="local_verify", telemetry_path=None, enable_web_search=False,
        )
        self.addCleanup(self.service.close)

    def ask(self, query: str, session: str = "beginner") -> str:
        return self.service.public_chat(query_text=query, session_id=session)["answer"]

    def test_monitor_budget_retains_workload_and_ownership(self) -> None:
        first = self.ask("Mình có 10 triệu, muốn mua máy để chơi Valorant với học Word. Mình chưa có gì.")
        self.assertIn("mua mới", first)
        self.assertNotIn("đã có sẵn linh kiện nào", first)
        monitor = self.ask("10 triệu đó tính luôn màn hình được không? Mình chưa có màn hình.")
        self.assertIn("cả thùng máy và màn hình", monitor)
        lowered = self.ask("Nếu chỉ còn 8 triệu thì nên bớt cái gì?")
        for expected in ("8.000.000", "Valorant", "Word", "màn hình", "mua mới", "đồ họa tích hợp"):
            self.assertIn(expected, lowered)
        self.assertNotIn("LCD 2004", monitor + lowered)
        self.assertNotIn("tặng kèm", monitor + lowered)
        quote = self.ask("Màn hình giá 1,5 triệu")
        self.assertIn("6.500.000", quote)
        self.assertNotIn("Valorant", self.ask("RAM khác ổ cứng thế nào?", "new-session"))

    def test_definition_coreference_and_troubleshooting(self) -> None:
        newly_built = self.ask("Mình mới ráp máy, quạt quay mà màn hình đen, phải kiểm tra gì?", "new-pc-black-screen")
        self.assertIn("RAM", newly_built)
        self.assertIn("HDMI", newly_built)
        intro = self.ask("Mình thấy RTX 4070 SUPER trên mạng. Nó là cái gì vậy?")
        self.assertIn("dòng card đồ họa", intro)
        self.assertNotIn("ASUS", intro)
        answer = self.ask("Con đó nhà mình có bộ nguồn 450W, cắm vào dùng luôn được không?")
        self.assertIn("650W", answer)
        self.assertIn("CHƯA ĐẠT KHUYẾN NGHỊ", answer)
        self.assertIn("tem bộ nguồn", self.ask("Mình xem số W ở đâu?"))
        self.assertIn("tắt máy", self.ask("RAM khác ổ cứng thế nào?"))
        failure = self.ask("Máy đang chơi thì tắt phụp. Giờ làm gì đầu tiên?")
        self.assertIn("ổ cắm", failure)
        self.assertIn("chỉ mất hình", failure)
        self.assertNotIn("BIOS", failure)
        self.assertIn("phần cứng máy tính", self.ask("Mai trời có mưa không?"))

    def test_open_qa_drops_unverified_retail_offer(self) -> None:
        generated: list[str] = []

        def model(_system: str, prompt: str, _max_tokens: int) -> str:
            generated.append(prompt)
            return "Màn hình được tặng kèm miễn phí."

        result = self.service.advisor.try_handle(
            "Màn hình máy tính có cần chân đế cao để dễ vệ sinh không?",
            mode="live_engine", llm_callable=model,
        )
        self.assertTrue(generated)
        self.assertIsNotNone(result)
        self.assertNotIn("tặng kèm", result["answer"])
        self.assertEqual(result["generation_fallback"], "no_accepted_grounded_answer")

    def test_open_live_qa_success_rejection_and_engine_error(self) -> None:
        advisor = self.service.advisor
        query = "Mặt bàn nhỏ đặt màn hình máy tính sao cho tiện?"

        def unavailable(*_args: object) -> str:
            raise RuntimeError("model temporarily unavailable")

        cases = (
            ("accepted", lambda *_: "Đặt màn hình ở giữa bàn, trước mặt bạn.", None),
            ("rejected", lambda *_: "Màn hình được tặng kèm miễn phí.", "no_accepted_grounded_answer"),
            ("empty", lambda *_: "", "no_accepted_grounded_answer"),
            ("error", unavailable, "no_accepted_grounded_answer"),
        )
        for session, model, fallback in cases:
            with self.subTest(session=session):
                result = advisor._handle_contextual_text_fallback(
                    query, session, advisor.memory.get_state(session), "live_engine", model, time.perf_counter(),
                )
                self.assertTrue(result["answer"])
                self.assertNotIn("tặng kèm", result["answer"])
                self.assertEqual(result.get("generation_fallback"), fallback)
                if fallback is None:
                    self.assertIn("ở giữa bàn", result["answer"])

    def test_beginner_sequences_keep_explicit_context(self) -> None:
        sequences = (
            ("buy", (
                ("Tui có 12 củ, muốn sắm máy cho em học Excel với chơi Liên Minh. Nhà chưa có máy nào.", ("Liên Minh", "mua mới")),
                ("Tính luôn màn hình nha, vẫn 12 củ.", ("Liên Minh", "Excel", "12.000.000")),
                ("Màn hình giá 1,8 triệu, còn bao nhiêu cho cái thùng?", ("10.200.000", "1.800.000")),
            )),
            ("laptop", (
                ("Em cần mang máy đi học mỗi ngày và chạy Word. Nên mua loại máy gì?", ("laptop văn phòng", "trọng lượng")),
                ("Có cần mua thêm card màn hình rời không?", ("không cần mua card", "Đồ họa tích hợp")),
            )),
            ("ram", (
                ("RAM để làm gì vậy?", ("giữ dữ liệu đang dùng",)),
                ("Máy có RAM 8GB, mở nhiều tab bị giật. Nâng gì trước?", ("16 GB", "khe trống")),
                ("Vậy mua thêm một thanh 8GB là được hả?", ("8 GB + 8 GB", "hai thanh 4 GB")),
                ("Làm sao kiểm tra máy dùng DDR4 hay DDR5?", ("msinfo32", "Task Manager")),
            )),
            ("storage", (
                ("Tắt máy thì ảnh lưu trong SSD có mất không?", ("vẫn còn",)),
                ("Ổ 500 GB mà Windows hiện ít hơn, có bị hư không?", ("466 GiB",)),
                ("SSD có giúp mở Windows nhanh hơn HDD không?", ("Windows được cài trên SSD",)),
            )),
            ("troubleshooting", (
                ("Máy đang chơi thì màn đen thui mà quạt vẫn quay, làm gì trước?", ("tín hiệu màn hình", "No signal")),
                ("Dây HDMI hơi lỏng, em có nên rút cắm lại không?", ("Tắt máy và màn hình",)),
                ("Nếu có mùi khét thì sao?", ("ngắt điện", "Đừng bật máy lại")),
            )),
            ("case", (
                ("Case ghi chứa card tối đa 320mm, card dài 340mm. Lắp được không?", ("Không lắp vừa", "20 mm")),
                ("Nếu bỏ quạt trước thì có chắc lắp vừa không?", ("Chưa thể chắc chắn",)),
                ("Card dài 300mm thì còn dư bao nhiêu?", ("dư 20 mm",)),
            )),
            ("iot", (
                ("Module LCD 2004 I2C cho Arduino dùng để làm gì?", ("4 dòng", "20 ký tự")),
                ("Cái màn hình đó dùng thay màn hình máy tính để học Word được không?", ("Không.", "HDMI")),
                ("Thế SDA và SCL là gì, nói dễ hiểu thôi.", ("chuyển dữ liệu", "nhịp đồng hồ")),
            )),
            ("scope", (
                ("RTX 4060 cần nguồn tầm bao nhiêu?", ("RTX 4060",)),
                ("Cảm ơn. Ngày mai ở Sài Gòn có mưa không?", ("dự báo thời tiết",)),
                ("Mua RTX 4060 có chắc được tặng màn hình không?", ("chưa xác minh", "RTX 4060")),
                ("Shop nào đang còn hàng hôm nay?", ("chưa xác minh", "cửa hàng")),
            )),
        )
        for session, turns in sequences:
            for query, required in turns:
                with self.subTest(session=session, query=query):
                    answer = self.ask(query, session)
                    for literal in required:
                        self.assertIn(literal, answer)

    def test_colloquial_gpu_choice_preserves_build_and_budget(self) -> None:
        session = "build-4060"
        self.assertIn("Chào", self.ask("chào ông nha", session))
        self.ask("tui muốn build pc", session)
        first = self.ask("ông build cho tui máy 15tr ik", session)
        self.assertIn("15.000.000", first)
        changed = self.ask("tui muốn 4060 cho mới", session)
        self.assertIn("RTX 4060", changed)
        self.assertIn("vượt ngân sách 15.000.000", changed)
        self.assertNotIn("chủ đề mở rộng", changed)
        state = self.service.advisor.memory.get_state(session)
        self.assertEqual(state.active_build["budget_vnd"], 15_000_000)
        self.assertEqual(state.active_build["parts"]["GPU"].gpu_series, "RTX 4060")
        confirmed = self.ask("build cho tui ik", session)
        self.assertIn("RTX 4060", confirmed)
        self.assertNotIn("RTX 3050", confirmed)
        self.assertIn("15.000.000", confirmed)
        self.assertIn("RTX 4060", self.ask("4060 giá bao nhiêu", session))
        self.assertEqual(state.active_build["parts"]["GPU"].gpu_series, "RTX 4060")
        self.ask("muốn dùng RTX 4070 SUPER với nguồn 450W có ổn không?", session)
        self.assertEqual(state.active_build["parts"]["GPU"].gpu_series, "RTX 4060")
        missing = self.ask("tui muốn dùng RTX 9999", session)
        self.assertIn("RTX 9999", missing)
        self.assertEqual(state.active_build["parts"]["GPU"].gpu_series, "RTX 4060")
        changed_again = self.ask("mình muốn dùng RX 6600", session)
        self.assertIn("RX 6600", changed_again)
        self.assertEqual(state.active_build["parts"]["GPU"].gpu_series, "RX 6600")
        fresh = self.ask("tui muốn 4060 cho mới", "fresh-4060")
        self.assertIn("mẫu RTX 4060", fresh)
        self.assertNotIn("chủ đề mở rộng", fresh)

    def test_peripheral_catalog_and_sourced_prices(self) -> None:
        for category in ("Monitor", "Keyboard", "Mouse", "Headset"):
            items = self.service.search_catalog(category=category)
            self.assertTrue(items)
            self.assertTrue(all(item["price_source"]["url"].startswith("https://") for item in items))
        self.assertIn("G102", self.ask("G102 giá bao nhiêu?"))
        keyboard = self.ask("Gợi ý phím cơ 75% dưới 1 triệu")
        self.assertIn("75%", keyboard)
        self.assertIn("https://", keyboard)
        self.assertIn("DareU", self.ask("Gợi ý tai nghe DareU dưới 500k"))
        screens = self.ask("Gợi ý màn hình dưới 2,2 triệu")
        self.assertIn("https://", screens)
        prices = [p.est_price_vnd for p in self.service.advisor.catalog.by_category["Monitor"] if p.price_source["url"] in screens]
        self.assertTrue(prices)
        self.assertTrue(all(price <= 2_200_000 for price in prices))
        self.assertIn("chưa tìm thấy", self.ask("Gợi ý màn hình dưới 500k"))

    def test_multiple_gpu_references_need_clarification(self) -> None:
        self.ask("So sánh RTX 5090 và RTX 4090")
        answer = self.ask("Con đó dùng nguồn 750W được không?")
        self.assertIn("RTX 5090 hay RTX 4090", answer)
        self.assertNotIn("CHƯA ĐẠT KHUYẾN NGHỊ", answer)


class TestSmartHardwareAdvisor(unittest.TestCase):
    def test_variants_pc_build_compat_followup_and_ood(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None)
        try:
            # 1. Catalog aggregation: RTX 5090 & RTX 3060 (both 3060 Ti and 3060 12GB)
            r5090 = svc.public_chat(query_text="5090 có mấy loại?", session_id="smart-test")
            self.assertIn("10 mẫu", r5090["answer"])
            self.assertIn("ASUS", r5090["answer"])
            self.assertGreaterEqual(len(r5090.get("suggestions", [])), 1)

            r3060 = svc.public_chat(query_text="có mấy loại 3060?", session_id="smart-test-2")
            self.assertIn("20 mẫu", r3060["answer"])
            self.assertIn("3060 Ti", r3060["answer"])
            self.assertIn("3060 12GB", r3060["answer"])

            # 2. General how-to build PC + full 8-component compatible table
            rbuild_how = svc.public_chat(query_text="cách build một máy theo cấu hình")
            self.assertIn("7 bước", rbuild_how["answer"])
            self.assertIn("5/5 Đạt", rbuild_how["answer"])
            for part_lbl in ("Vi xử lý (CPU)", "Bo mạch chủ", "Bộ nhớ (RAM)", "Nguồn (PSU)", "Vỏ máy (Case)"):
                self.assertIn(part_lbl, rbuild_how["answer"])

            # 3. High-end RTX 5090 PC build verifies high wattage PSU (>= 1000W)
            rbuild_5090 = svc.public_chat(query_text="tư vấn build PC chơi game 4K RTX 5090, ưu tiên Intel, chốt luôn")
            self.assertIn("RTX 5090", rbuild_5090["answer"])
            self.assertIn("12V-2x6", rbuild_5090["answer"])

            # 4. Comparison & PSU compatibility check
            rcmp = svc.public_chat(query_text="So sánh RTX 5090 và RTX 4090")
            self.assertIn("32GB", rcmp["answer"])
            self.assertIn("24GB", rcmp["answer"])

            rcompat = svc.public_chat(query_text="Nguồn 750W có cân nổi RTX 5080 không?")
            self.assertIn("CHƯA ĐẠT KHUYẾN NGHỊ", rcompat["answer"])

            # 5. Multi-turn follow-up memory ("build máy với con đó" after asking about 5090)
            rfollow = svc.public_chat(query_text="build máy với con đó đi", session_id="smart-test")
            self.assertIn("5090", rfollow["answer"])

            # 6. Conceptual hardware QA & strict non-hardware OOD refusal
            rconcept = svc.public_chat(query_text="PCIe 5.0 khác PCIe 4.0 thế nào?")
            self.assertIn("PCIe 5.0", rconcept["answer"])

            rood = svc.public_chat(query_text="Cách nấu phở bò ngon nhất?")
            self.assertIn("chưa có thông tin chính xác", rood["answer"].lower())
        finally:
            svc.close()


class TestExpertHardwarePlaybook(unittest.TestCase):
    def test_all_real_world_consulting_pillars(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            cases = [
                ("Phân bổ ngân sách cho từng linh kiện như thế nào?", ("40–50%", "20–25%")),
                ('"Nghẽn cổ chai" (Bottleneck) là gì và có đáng lo không?', ("Nghẽn cổ chai", "cùng phân khúc")),
                ("Nên mua linh kiện mới hay linh kiện cũ (2nd-hand)?", ("PSU", "2nd-hand")),
                ("Làm sao biết CPU có lắp vừa Mainboard không?", ("Socket", "Chipset", "BIOS")),
                ("RAM DDR4 và DDR5 có lắp lẫn được không?", ("Không thể lắp lẫn", "điện áp")),
                ("Làm sao chắc chắn GPU và tản nhiệt lắp vừa vỏ case?", ("Max GPU Length", "ATX")),
                ("Cần bộ nguồn (PSU) công suất bao nhiêu là đủ?", ("150–250W", "80 Plus")),
                (
                    "Nên dùng tản nhiệt khí hay tản nhiệt nước (AIO) và lắp quạt vỏ case theo hướng nào?",
                    ("tháp đôi", "AIO", "áp suất dương"),
                ),
                ("Có cần mua thêm keo tản nhiệt rời không?", ("đi kèm sẵn", "nilon")),
                ("Tự lắp PC có khó không và cần dụng cụ gì?", ("tua-vít", "ngàm khóa")),
                ("Cắm dây màn hình vào Mainboard hay Card đồ họa?", ("Card đồ họa rời", "DisplayPort")),
                ("Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?", ("EZ Debug LED", "DRAM")),
                ("Sau khi cài Windows xong cần làm những bước nào?", ("XMP", "EXPO", "Driver")),
                ("Xin chào, bạn hỗ trợ được gì?", (f"{len(svc.advisor.catalog.products):,}".replace(",", "."), "tương thích")),
            ]
            for query, expected_terms in cases:
                res = svc.public_chat(query_text=query, session_id="playbook-test")
                ans = res["answer"]
                for term in expected_terms:
                    self.assertIn(term, ans, f"Missing '{term}' for query: {query}")
                self.assertGreaterEqual(len(res.get("suggestions", [])), 2)

            # Compound budget + build query covers BOTH budget & 8-part build
            compound = svc.public_chat(
                query_text="Phân bổ ngân sách thế nào và cách build một máy PC chuẩn với RTX 3060?"
            )
            self.assertIn("40–50%", compound["answer"])
            self.assertIn("5/5 Đạt", compound["answer"])

            # Non-hardware OOD must still be refused cleanly
            ood = svc.public_chat(query_text="Cách nấu phở bò ngon nhất?")
            self.assertIn("chưa có thông tin chính xác", ood["answer"].lower())
        finally:
            svc.close()


class TestConversationalBudgetAndMemory(unittest.TestCase):
    def test_budget_10tr_owned_3060_and_multi_turn_typo_followup(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            # 1. Exact 10tr budget build asks missing criteria first, then Turn 2 outputs full 8-part build
            b10_ask = svc.public_chat(
                query_text="đề xuất 1 cấu hình khoảng 10 tr và giá tiền cho từng linh kiện",
                session_id="u-budget-10",
            )
            self.assertIn("hỏi thêm", b10_ask["answer"].lower())
            self.assertIn("10 triệu", b10_ask["answer"])

            b10 = svc.public_chat(
                query_text="Văn phòng + LOL Full HD, ưu tiên AMD, mua mới 100%, chốt luôn",
                session_id="u-budget-10",
            )
            self.assertIn("Giá tham khảo", b10["answer"])
            self.assertIn("Tổng chi phí dự kiến cần mua", b10["answer"])
            self.assertIn("5/5 Đạt", b10["answer"])

            # 2. Owned RTX 3060 asks clarifying questions first -> Turn 2 builds with 0đ GPU!
            o1_ask = svc.public_chat(
                query_text="h tui có 1 con 3060 muốn build thành 1 cái pc để chơi game",
                session_id="u-owned-3060-a",
            )
            self.assertIn("RTX 3060", o1_ask["answer"])
            self.assertIn("hỏi thêm", o1_ask["answer"].lower())

            o1 = svc.public_chat(
                query_text="Chơi Valorant Full HD, thích Intel, chốt luôn",
                session_id="u-owned-3060-a",
            )
            self.assertIn("0 đ (Đã có sẵn)", o1["answer"])
            self.assertIn("RTX 3060", o1["answer"])
            self.assertIn("5/5 Đạt", o1["answer"])

            o1_b = svc.public_chat(
                query_text="nếu ngân sách tầm 10tr cho mấy món còn lại thôi thì sao?",
                session_id="u-owned-3060-a",
            )
            self.assertIn("0 đ (Đã có sẵn)", o1_b["answer"])
            self.assertIn("Tổng chi phí dự kiến cần mua", o1_b["answer"])

            o2 = svc.public_chat(
                query_text="h tui có sẵn 1 con 3060 muốn build PC chơi game Full HD tầm 10tr Intel, chốt luôn",
                session_id="u-owned-3060-b",
            )
            self.assertIn("0 đ (Đã có sẵn)", o2["answer"])
            self.assertIn("Tổng chi phí dự kiến cần mua", o2["answer"])

            # 3. Multi-turn catalog + typo 'asu' -> ASUS + ordinal drilldown + build + AMD switch
            t1 = svc.public_chat(query_text="có mấy loại 3060?", session_id="u-multi")
            self.assertIn("20 mẫu", t1["answer"])

            t2 = svc.public_chat(query_text="đưa tui coi mấy loại của asu", session_id="u-multi")
            self.assertIn("8 mẫu", t2["answer"])
            self.assertIn("ASUS", t2["answer"])
            self.assertIn("Giá tham khảo", t2["answer"])

            t3 = svc.public_chat(query_text="con đầu tiên giá bao nhiêu và dài mấy mm?", session_id="u-multi")
            self.assertIn("ASUS", t3["answer"])
            self.assertIn("Giá tham khảo", t3["answer"])

            t4 = svc.public_chat(
                query_text="lấy con đầu tiên build thành PC chơi game khoảng 15 triệu",
                session_id="u-multi",
            )
            self.assertIn("5/5 Đạt", t4["answer"])

            t5 = svc.public_chat(query_text="đổi sang CPU AMD đi", session_id="u-multi")
            self.assertIn("AMD", t5["answer"])
            self.assertIn("AM", t5["answer"])
        finally:
            svc.close()


class TestMultimodalSttAndBudgetAccuracy(unittest.TestCase):
    def test_blur_sharp_contradiction_stt_and_budget_convergence(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            # 1. Blurry PCB image refuses & offers photography suggestions
            blur_p = PROJECT_ROOT / "data/train_val_router/images/blur_pcb_000.png"
            r_blur = svc.public_chat(
                query_text="Linh kiện trong ảnh này là gì?",
                image_bytes=blur_p.read_bytes(),
                image_filename="blur_pcb_000.png",
                session_id="mm-1",
            )
            self.assertIn("hơi mờ", r_blur["answer"])
            self.assertGreaterEqual(len(r_blur.get("suggestions", [])), 2)

            # 2. Sharp label image + casual caption rescues cleanly -> VND price + text follow-up works!
            sharp_p = PROJECT_ROOT / "data/train_val_router/images/vis_sharp_015.png"
            r_sharp = svc.public_chat(
                query_text="Linh kiện trong ảnh này dùng giao tiếp gì?",
                image_bytes=sharp_p.read_bytes(),
                image_filename="vis_sharp_015.png",
                session_id="mm-2",
            )
            self.assertIn("Arc B580", r_sharp["answer"])
            self.assertIn("Giá tham khảo thị trường", r_sharp["answer"])

            r_fu = svc.public_chat(
                query_text="Build PC chơi game tầm 20 triệu với con đó đi",
                session_id="mm-2",
            )
            self.assertIn("Arc B580", r_fu["answer"])
            self.assertIn("5/5 Đạt", r_fu["answer"])

            # 3. Spoken Vietnamese-English code-switching normalizes & routes properly (2-turn confirm)
            r_stt_ask = svc.public_chat(
                query_text="bêu một bộ máy tầm hai mươi triệu chơi game hai ka",
                session_id="stt-20",
            )
            self.assertIn("2K", r_stt_ask["answer"])
            r_stt = svc.public_chat(
                query_text="Ưu tiên Intel, chốt luôn",
                session_id="stt-20",
            )
            self.assertIn("5/5 Đạt", r_stt["answer"])
            self.assertNotIn("GTX", r_stt["answer"])

            # 4. Budget convergence 10tr, 15tr, 20tr, 25tr, 35tr, 50tr (modern non-GTX GPUs & accurate VND target)
            import re
            for target_m in (10, 15, 20, 25, 35, 50):
                res = svc.public_chat(
                    query_text=f"tư vấn build cấu hình PC chơi game tầm {target_m}tr, chốt luôn",
                    session_id=f"conv-{target_m}",
                )
                ans = res["answer"]
                self.assertNotIn("GTX", ans, f"Legacy GTX unexpectedly picked for {target_m}tr")
                m = re.search(r"\*\*Tổng chi phí dự kiến cần mua\*\*:\s*\*\*([\d.]+)\s*đ\*\*", ans)
                self.assertIsNotNone(m, f"Missing total cost for {target_m}tr")
                total_vnd = int(m.group(1).replace(".", ""))
                target_vnd = target_m * 1_000_000
                if total_vnd > target_vnd:
                    self.assertIn(f"vượt ngân sách {format_vnd(target_vnd)} khoảng {format_vnd(total_vnd - target_vnd)}", ans)
        finally:
            svc.close()


class TestScreenshotReplaysAndGuidedBuild(unittest.TestCase):
    def test_screenshot_scenarios_and_ask_back_intake(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            # Replay Screenshot 1 + 2: ALWAYS ask clarifying questions first even with 3060 + 10tr!
            s1_ask = svc.public_chat(
                query_text="Tui có sẵn 1 con RTX 3060 muốn build thành 1 cái PC chơi game tầm 10 triệu",
                session_id="scr-12",
            )
            self.assertIn("RTX 3060", s1_ask["answer"])
            self.assertIn("10 triệu", s1_ask["answer"])
            self.assertIn("hỏi thêm", s1_ask["answer"].lower())

            s1 = svc.public_chat(
                query_text="Chơi Valorant Full HD, ưu tiên Intel, chốt luôn",
                session_id="scr-12",
            )
            self.assertIn("2x8GB", s1["answer"])  # Dual-Channel RAM priority
            self.assertIn("0 đ (Đã có sẵn)", s1["answer"])

            s2 = svc.public_chat(query_text="chắc k ba ram mắc mà", session_id="scr-12")
            self.assertIn("DDR4", s2["answer"])
            self.assertIn("DDR5", s2["answer"])
            self.assertNotIn("hình ảnh", s2["answer"].lower())
            self.assertNotIn("3 dòng RAM", s2["answer"])

            # Replay Screenshot 3: underspecified build with "buid" typo -> ask criteria first!
            s3_1 = svc.public_chat(
                query_text="cho tôi giá buid đầy đủ một bộ pc để phục vụ đầy đủ việc văn phòng và chơi game giải trí",
                session_id="scr-3",
            )
            self.assertIn("hỏi thêm", s3_1["answer"].lower())
            self.assertIn("Ngân sách", s3_1["answer"])

            s3_2 = svc.public_chat(query_text="giá nhiêu", session_id="scr-3")
            self.assertIn("10", s3_2["answer"])
            self.assertIn("15 triệu", s3_2["answer"])
            self.assertNotIn("$", s3_2["answer"])
            self.assertNotIn("Montech", s3_2["answer"])

            s3_3 = svc.public_chat(query_text="tầm 15 triệu, mua mới hết", session_id="scr-3")
            self.assertIn("5/5 Đạt", s3_3["answer"])
            self.assertIn("2x8GB", s3_3["answer"])

            s3_4 = svc.public_chat(query_text="giá nhiêu", session_id="scr-3")
            self.assertIn("Tổng chi phí dự kiến cần mua", s3_4["answer"])
            self.assertNotIn("$", s3_4["answer"])
        finally:
            svc.close()


class TestPricingWebSearchAndLan(unittest.TestCase):
    def test_5090_price_lookup_keeps_pc_bundle_out_of_retail_range(self) -> None:
        from src.app.retail_prices import is_retail_price

        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            offers = svc.advisor.catalog.retail_prices.lookup("GPU", "giá RTX 5090", gpu="RTX 5090")
            retail = [offer for offer in offers if is_retail_price(offer)]
            bundle = next(offer for offer in offers if offer["retailer"] == "HACOM" and "windforce" in offer["source_url"])
            self.assertEqual(bundle["purchase_type"], "bundle_only")
            self.assertFalse(is_retail_price(bundle))
            self.assertTrue(any(offer["retailer"] == "Nguyễn Công PC" for offer in retail))
            answer = svc.public_chat(query_text="tất cả giá RTX 5090", session_id="5090-all")["answer"]
            self.assertIn(format_vnd(retail[0]["price_vnd"]), answer.splitlines()[1])
            self.assertIn(format_vnd(retail[-1]["price_vnd"]), answer.splitlines()[1])
            self.assertIn("chỉ bán kèm PC", answer)
            self.assertIn(bundle["source_url"], answer)
            self.assertTrue(all(offer["source_url"] in answer for offer in offers))
            shop = svc.public_chat(query_text="giá RTX 5090 Windforce tại HACOM", session_id="5090-hacom")["answer"]
            self.assertIn("Chưa có giá mua lẻ còn hàng", shop)
            self.assertNotIn("kccshop.vn", shop)
        finally:
            svc.close()

    def test_budget_currency_and_listing_variant_matching(self) -> None:
        for spelling in ("15tr5", "15,5 triệu", "15.500.000 đồng", "15500000 VND"):
            self.assertEqual(parse_budget_vnd(spelling), 15_500_000)
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            index = svc.advisor.catalog.retail_prices
            offers = index.lookup("GPU", "RTX 4060 8GB giá bao nhiêu", gpu="RTX 4060")
            self.assertTrue(offers)
            self.assertFalse(any("4060 ti" in row["product_name"].lower() for row in offers))
            self.assertFalse(index.lookup("GPU", "RTX 4060 16GB giá bao nhiêu", gpu="RTX 4060"))
            out = svc.public_chat(query_text="RTX 4060 8GB giá bao nhiêu?", session_id="retail-4060")["answer"]
            self.assertIn(offers[0]["source_url"], out)
            self.assertIn(format_vnd(offers[0]["price_vnd"]), out)
            ordinal = svc.public_chat(query_text="con đầu tiên giá bao nhiêu?", session_id="retail-4060")["answer"]
            self.assertIn(offers[0]["source_url"], ordinal)
        finally:
            svc.close()

    def test_2026_prices_mocked_web_search_and_lan_ip(self) -> None:
        from src.app.standalone_server import detect_lan_ipv4_addresses
        from src.app.web_search import WebSearchResult

        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=True)
        try:
            # 1. Verify recalibrated 2026 Vietnamese retail prices
            d5_5200 = svc.advisor.catalog.by_sku["cmk532gbg2x5200cl40-13"]
            self.assertEqual(d5_5200.speed_mhz, 5200)
            self.assertGreaterEqual(d5_5200.est_price_vnd, 3_200_000)
            d4_dual = svc.advisor.catalog.by_sku["cmk16gbg2x3200cl16-02"]
            self.assertEqual(d4_dual.price_source["match"], "comparable")
            self.assertTrue(d4_dual.price_source["url"].startswith("https://"))

            # 2. Mock web searcher for unknown hardware & live price verification
            class _FakeWebSearcher:
                def __init__(self) -> None:
                    self.calls: list[str] = []

                def search_hardware_vietnam(self, query: str, price_focus: bool = False, max_results: int | None = None):
                    self.calls.append(query)
                    return [
                        WebSearchResult(
                            title="Giá RAM DDR5 32GB 6000MHz chính hãng tại GearVN",
                            url="https://gearvn.com/collections/ram-ddr5-32gb",
                            snippet="Kit RAM DDR5 32GB (2x16GB) 5200-6000MHz giá từ 3.350.000đ đến 4.500.000đ.",
                            domain="gearvn.com",
                        )
                    ]

                @staticmethod
                def format_results_markdown(results, header="### Kết quả"):
                    return header + "\n1. **[" + results[0].title + "](" + results[0].url + ")**\n   " + results[0].snippet

            fake_ws = _FakeWebSearcher()
            svc.advisor.web_searcher = fake_ws

            # 2a. Unknown hardware: irrelevant web pages (about RAM) must be REJECTED, answer honestly says not released/unverified
            r_unk = svc.public_chat(query_text="Card đồ họa RTX 6090 Titan giá bao nhiêu?", session_id="ws-1")
            self.assertNotIn("https://gearvn.com/collections/ram-ddr5-32gb", r_unk["answer"])
            self.assertIn("chưa tìm thấy nguồn đáng tin cậy", r_unk["answer"])
            self.assertIn("chưa được hãng công bố", r_unk["answer"])
            self.assertEqual(r_unk["citations"], [])
            self.assertEqual(len(fake_ws.calls), 1)

            # 2a'. Rumor / leak / forum pages about unreleased RTX 6090 MUST also be rejected
            class _RumorWebSearcher(_FakeWebSearcher):
                def search_hardware_vietnam(self, query: str, price_focus: bool = False, max_results: int | None = None):
                    self.calls.append(query)
                    return [
                        WebSearchResult(
                            title="RTX 6090 AI Edition 48GB ra mắt tháng 9/2025",
                            url="https://vnxf.vn/threads/rtx-6090-ra-mat.123/",
                            snippet="Bài viết diễn đàn đồn đoán về RTX 6090.",
                            domain="vnxf.vn",
                        ),
                        WebSearchResult(
                            title="NVIDIA RTX 6090 Rubin release leak - Moore's Law Is Dead",
                            url="https://www.notebookcheck.net/RTX-6090-leak.html",
                            snippet="Leaked rumors claim RTX 6090 may arrive in 2027.",
                            domain="notebookcheck.net",
                        ),
                        WebSearchResult(
                            title="NVIDIA Rubin RTX 6090 news & rumors",
                            url="https://www.techpowerup.com/news/rtx-6090-rumors",
                            snippet="Early rumors regarding next-gen Rubin lineup in 2027.",
                            domain="techpowerup.com",
                        ),
                    ]

            svc.advisor.web_searcher = _RumorWebSearcher()
            r_rumor = svc.public_chat(query_text="RTX 6090 khi nào ra mắt?", session_id="ws-1b")
            self.assertNotIn("vnxf.vn", r_rumor["answer"])
            self.assertNotIn("notebookcheck.net", r_rumor["answer"])
            self.assertNotIn("techpowerup.com", r_rumor["answer"])
            self.assertIn("chưa được hãng công bố", r_rumor["answer"])
            self.assertIn("chưa ra mắt chính thức", r_rumor["answer"])
            self.assertEqual(r_rumor["citations"], [])

            # 2a''. Official / major Vietnamese retail product pages with matching SKU ARE allowed
            class _VerifiedRetailWebSearcher(_FakeWebSearcher):
                def search_hardware_vietnam(self, query: str, price_focus: bool = False, max_results: int | None = None):
                    self.calls.append(query)
                    return [
                        WebSearchResult(
                            title="CPU Intel Core Ultra 5 245K chính hãng tại GearVN",
                            url="https://gearvn.com/products/cpu-intel-core-ultra-5-245k",
                            snippet="Intel Core Ultra 5 245K LGA1851 chính hãng bảo hành 36 tháng.",
                            domain="gearvn.com",
                        )
                    ]

            svc.advisor.web_searcher = _VerifiedRetailWebSearcher()
            r_rel = svc.public_chat(query_text="Tìm trên mạng giá CPU Intel Core Ultra 5 245K", session_id="ws-1c")
            self.assertIn("https://gearvn.com/products/cpu-intel-core-ultra-5-245k", r_rel["answer"])
            svc.advisor.web_searcher = fake_ws

            # 2b. Explicit non-hardware OOD MUST NOT trigger web search and still refuses strictly
            r_ood = svc.public_chat(query_text="Cách nấu phở bò ngon nhất?", session_id="ws-2")
            self.assertIn("chưa có thông tin chính xác", r_ood["answer"].lower())
            self.assertEqual(len(fake_ws.calls), 1)

            # 2c. LAN IP helper returns reachable non-loopback IPv4 strings safely
            lan_ips = detect_lan_ipv4_addresses()
            self.assertIsInstance(lan_ips, list)
            for ip in lan_ips:
                self.assertFalse(ip.startswith("127."))
        finally:
            svc.close()


class TestRealUserBugFixes(unittest.TestCase):
    def test_all_11_real_user_bugs_fixed(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            # Bugs #1, #2, #3: Casual slang 'rap 1 dan pc' -> ask criteria -> real Intel iGPU (NOT -F!) -> PSU check -> upgrade 15tr -> exclude owned SSD
            j1_1 = svc.public_chat(query_text="ê muốn rap 1 dàn pc chơi lol với valorant á", session_id="bug-j1")
            self.assertIn("Ngân sách", j1_1["answer"])
            self.assertIn("chơi game", j1_1["answer"])

            j1_2 = svc.public_chat(query_text="tầm 12tr thôi nha, chưa có gì hết, thích intel", session_id="bug-j1")
            self.assertIn("5/5 Đạt", j1_2["answer"])
            self.assertNotIn("12490F", j1_2["answer"])
            self.assertNotIn("Radeon", j1_2["answer"])

            j1_3 = svc.public_chat(query_text="ủa sao nguồn có 550w vậy đủ ko", session_id="bug-j1")
            self.assertIn("ĐỦ CÔNG SUẤT", j1_3["answer"])

            j1_4 = svc.public_chat(query_text="đổi lên 15tr đi cho mạnh hơn", session_id="bug-j1")
            self.assertIn("5/5 Đạt", j1_4["answer"])

            j1_5 = svc.public_chat(query_text="mà tui có sẵn 1 ổ ssd 1tb rồi bỏ ssd ra đc ko", session_id="bug-j1")
            self.assertIn("0 đ (Đã có sẵn)", j1_5["answer"])
            self.assertIn("SSD", j1_5["answer"])

            # Bug #3 (RAM upgrade delta) & Bug #5 (Cross-brand CPU equivalent)
            svc.public_chat(
                query_text="Tui có sẵn 1 con RTX 3060 muốn build PC chơi game Full HD tầm 10 triệu Intel, chốt luôn",
                session_id="bug-j2",
            )
            j2_cpu = svc.public_chat(
                query_text="còn con cpu i5 12490f này mạnh ngang con nào của amd?",
                session_id="bug-j2",
            )
            self.assertIn("AMD Ryzen", j2_cpu["answer"])
            self.assertIn("12490F", j2_cpu["answer"])

            j2_ram = svc.public_chat(
                query_text="nâng ram lên 32gb thì thêm bao nhiêu tiền?",
                session_id="bug-j2",
            )
            self.assertIn("Chênh lệch nâng RAM", j2_ram["answer"])
            self.assertIn("32GB", j2_ram["answer"])

            # Bug #4: GPU natural comparison
            cmp_gpu = svc.public_chat(query_text="RTX 5070 Ti so với RX 9070 XT con nào ngon hơn?")
            self.assertIn("RTX 5070 Ti", cmp_gpu["answer"])
            self.assertIn("RX 9070 XT", cmp_gpu["answer"])
            self.assertIn("VRAM", cmp_gpu["answer"])

            # Bug #5: CPU vs CPU comparison including Ryzen 5 7500F vs Core i5-14400F (must report no iGPU for both F chips)
            cmp_cpu = svc.public_chat(query_text="Intel Core i5-14400F vs Ryzen 5 7500F chọn con nào?")
            self.assertIn("14400F", cmp_cpu["answer"])
            self.assertIn("7500F", cmp_cpu["answer"])
            self.assertIn("AM5", cmp_cpu["answer"])
            self.assertIn("Không có | Không có", cmp_cpu["answer"])

            # Bug #6: Case length mm vs GPU clearance
            case_chk = svc.public_chat(query_text="vỏ case của tui dài 300mm lắp vừa rtx 5080 không?")
            self.assertIn("300mm", case_chk["answer"])
            self.assertIn("RTX 5080", case_chk["answer"])

            # Bugs #7, #8, #11: Playbook PCIe backward compat, RAM asymmetric Flex Mode, CL30 vs CL36, and đen màn hình
            self.assertIn("tương thích ngược", svc.public_chat(query_text="SSD PCIe 5.0 có lắp lên main B760 được không?")["answer"].lower())
            self.assertIn("Flex Mode", svc.public_chat(query_text="cắm 1 thanh ram 8gb với 1 thanh 16gb chạy chung được không?")["answer"])
            self.assertIn("10.0 ns", svc.public_chat(query_text="RAM bus 6000 CL30 khác gì CL36?")["answer"])
            self.assertIn("EZ Debug LED", svc.public_chat(query_text="máy tui bật lên quạt quay vù vù mà màn hình đen thui")["answer"])

            # Bugs #9 & #10 (offline guard): Price catalog fallback & unreleased guard without generic checklist
            ram_price = svc.public_chat(query_text="Giá thực tế RAM DDR5 32GB 6000 hôm nay bao nhiêu?")
            self.assertIn("DDR5", ram_price["answer"])
            self.assertNotIn("3 vòng kiểm tra", ram_price["answer"])

            unrel = svc.public_chat(query_text="RTX 6090 khi nào ra mắt?")
            self.assertIn("RTX 6090", unrel["answer"])
            self.assertNotIn("3 vòng kiểm tra", unrel["answer"])

            # Bonus: Flagship RTX 5090 + 90tr build includes CPU bottleneck advisory
            b5090_90 = svc.public_chat(
                query_text="build bộ máy RTX 5090 tầm 90 triệu Intel Full HD, chốt luôn",
                session_id="bug-5090-bn",
            )
            self.assertIn("Bottleneck", b5090_90["answer"])
        finally:
            svc.close()


class TestGolden40InteractiveSuite(unittest.TestCase):
    def test_reranker_threshold_self_check_rewriting_and_golden_40(self) -> None:
        from src.app.smart_advisor import build_clean_context, self_check_llm_answer
        from src.retrieval.hybrid_retriever import RetrievedChunk

        # 1. Context threshold & metadata prefix unit check
        sample_chunks = [
            RetrievedChunk(
                doc_id="D1",
                chunk_id="C1",
                text="RTX 5090 575W",
                product_name="ASUS ROG RTX 5090",
                category="GPU",
                brand="ASUS",
                sku="ROG-OC-RTX5090-32GB",
                rerank_score=0.72,
            ),
            RetrievedChunk(
                doc_id="D2",
                chunk_id="C2",
                text="Noise chunk",
                product_name="Generic Case",
                category="Case",
                brand="Other",
                sku="CASE-01",
                rerank_score=0.18,
            ),
        ]
        ctx_str, kept = build_clean_context(sample_chunks, backend="cross_encoder", max_docs=3)
        self.assertEqual(len(kept), 1)
        self.assertIn("[ASUS ROG RTX 5090 | ASUS | GPU]", ctx_str)
        self.assertNotIn("Noise chunk", ctx_str)

        # 2. Self-check rejects hallucinated image/USD leakage on text-only replies
        self.assertEqual(self_check_llm_answer("Trong hình ảnh bạn gửi là 3 dòng RAM giá $199.", text_only=True), "")
        self.assertIn("550W", self_check_llm_answer("Nguồn 550W đủ ổn định cho RTX 3060.", text_only=True))

        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            # 3. Group 1 (10 queries): Exact specs & prices
            g1 = [
                ("ROG-OC-RTX5090-32GB công suất bao nhiêu W?", "575W"),
                ("CMK532GBG2X5200CL40-13 bus bao nhiêu?", "5200"),
                ("BX8071512490F dùng socket nào?", "LGA1700"),
                ("5090 có mấy loại?", "10 mẫu"),
                ("có mấy loại 3060?", "20 mẫu"),
                ("Mainboard B760M có mấy loại của ASUS?", "8 mẫu"),
                ("Liệt kê nguồn 1000W ATX 3.1", "1000W"),
                ("SSD PCIe 5.0 có lắp lên main B760 được không?", "tương thích ngược"),
                ("RAM bus 6000 CL30 khác gì CL36?", "10.0 ns"),
                ("cắm 1 thanh ram 8gb với 1 thanh 16gb chạy chung được không?", "Flex Mode"),
            ]
            for q, expected in g1:
                ans = svc.public_chat(query_text=q, session_id="g1")["answer"]
                self.assertIn(expected.lower(), ans.lower(), f"G1 failed for {q}")

            # 4. Group 2 (10 queries): Builds, PSU checks, Case mm & Comparisons
            g2 = [
                ("cách build một máy theo cấu hình", "5/5 Đạt"),
                ("build PC tầm 10tr văn phòng LOL, AMD, chốt luôn", "5/5 Đạt"),
                ("build PC tầm 15tr chơi game FHD Intel, chốt luôn", "5/5 Đạt"),
                ("build PC tầm 25tr 2K Intel, chốt luôn", "5/5 Đạt"),
                ("build PC tầm 35tr AMD, chốt luôn", "5/5 Đạt"),
                ("Nguồn 750W có cân nổi RTX 5080 không?", "CHƯA ĐẠT"),
                ("vỏ case của tui dài 300mm lắp vừa rtx 5080 không?", "KHÔNG LẮP VỪA"),
                ("So sánh RTX 5090 và RTX 4090", "32GB"),
                ("RTX 5070 Ti so với RX 9070 XT con nào ngon hơn?", "RX 9070 XT"),
                ("Intel Core i5-14400F vs Ryzen 5 7500F chọn con nào?", "AM5"),
            ]
            for q, expected in g2:
                ans = svc.public_chat(query_text=q, session_id=f"g2-{hash(q)}")["answer"]
                self.assertIn(expected, ans, f"G2 failed for {q}")

            # 5. Group 3 (10 queries): Multi-turn Coreference & Pre-Router Query Rewriting + 3-Layer Trace
            r_anchor = svc.chat(query_text="ROG-OC-RTX5090-32GB công suất bao nhiêu W?", session_id="g3-rewrite")
            self.assertIn("575W", r_anchor["answer"])
            self.assertEqual(r_anchor["debug_trace"]["context_source"], "hybrid_rag")

            r_psu = svc.chat(query_text="Con này nguồn 750W đủ không?", session_id="g3-rewrite")
            self.assertTrue(r_psu["debug_trace"]["query_rewritten"])
            self.assertIn("RTX 5090", r_psu["debug_trace"]["rewritten_query"])
            self.assertIn("CHƯA ĐẠT", r_psu["answer"])

            r_case = svc.chat(query_text="Vỏ case dài 340mm lắp vừa em này không?", session_id="g3-rewrite")
            self.assertTrue(r_case["debug_trace"]["query_rewritten"])
            self.assertIn("KHÔNG LẮP VỪA", r_case["answer"])

            r_dim = svc.chat(query_text="Em này dài bao nhiêu mm?", session_id="g3-rewrite")
            self.assertTrue(r_dim["debug_trace"]["query_rewritten"])
            self.assertIn("357", r_dim["answer"])

            # Sharp image -> text pronoun follow-up
            sharp_p = PROJECT_ROOT / "data/train_val_router/images/vis_sharp_015.png"
            r_img = svc.public_chat(
                query_text="cái này ngon ko bạn?",
                image_bytes=sharp_p.read_bytes(),
                image_filename="vis_sharp_015.png",
                session_id="g3-img",
            )
            self.assertIn("Arc B580", r_img["answer"])
            r_img_fu = svc.chat(query_text="Cái trong ảnh dùng nguồn 650W đủ không?", session_id="g3-img")
            self.assertTrue(r_img_fu["debug_trace"]["query_rewritten"])
            self.assertIn("Arc B580", r_img_fu["answer"])

            # Catalog brand filter + ordinal + build + SSD remove + RAM upgrade
            self.assertIn("20 mẫu", svc.public_chat(query_text="có mấy loại 3060?", session_id="g3-cat")["answer"])
            self.assertIn("ASUS", svc.public_chat(query_text="mấy con asu đâu", session_id="g3-cat")["answer"])
            self.assertIn("5/5 Đạt", svc.public_chat(query_text="lấy con đầu tiên build tầm 15tr", session_id="g3-cat")["answer"])
            self.assertIn("0 đ (Đã có sẵn)", svc.public_chat(query_text="bỏ ssd ra vì tui có sẵn 1tb rồi", session_id="g3-cat")["answer"])
            self.assertIn("Chênh lệch nâng RAM", svc.public_chat(query_text="nâng ram lên 32gb thêm bao nhiêu tiền", session_id="g3-cat")["answer"])

            # 6. Group 4 (10+ queries): Hallucination traps, GPU TDP/case follow-up, AIO guide, OOD & telemetry check
            r_5090_tdp = svc.chat(
                query_text="RTX 5090 có TDP bao nhiêu W và cần nguồn tối thiểu bao nhiêu?",
                session_id="g4-5090",
            )
            self.assertIn("575W", r_5090_tdp["answer"])
            self.assertIn("1000W", r_5090_tdp["answer"])
            r_5090_case = svc.chat(
                query_text="Thế con đó dài khoảng bao nhiêu mm, vỏ case 340mm lắp vừa không?",
                session_id="g4-5090",
            )
            self.assertTrue(r_5090_case["debug_trace"]["query_rewritten"])
            self.assertIn("RTX 5090", r_5090_case["answer"])
            self.assertIn("340mm", r_5090_case["answer"])

            r_aio = svc.public_chat(
                query_text="Giải thích ngắn gọn giúp mình khi nào nên dùng tản nhiệt khí, khi nào nên lên tản nước AIO?",
                session_id="g4-aio",
            )
            self.assertIn("Dual-Tower", r_aio["answer"])
            self.assertIn("AIO", r_aio["answer"])

            r_gold = svc.chat(
                query_text="Hôm nay giá vàng SJC bao nhiêu tiền?",
                session_id="g4-aio",
            )
            self.assertIn("chưa có thông tin chính xác", r_gold["answer"].lower())
            self.assertEqual(r_gold["citations"], [])
            self.assertEqual(r_gold["route_state"], "BLURRY_OR_IRRELEVANT")

            # 6b. Full 1,650-product pricing coverage & screenshot price replay ("giá mà" / "giá của 5050")
            self.assertGreaterEqual(sum(not p.doc_id.startswith("PERIPHERAL_") for p in svc.advisor.catalog.products), 1650)
            for prod in svc.advisor.catalog.products:
                minimum_price = 1 if prod.price_source else 250_000
                self.assertGreaterEqual(prod.est_price_vnd, minimum_price, f"Unpriced product: {prod.doc_id}")

            r_5050 = svc.chat(query_text="RTX 5050 có TDP bao nhiêu W?", session_id="g4-5050")
            self.assertIn("RTX 5050", r_5050["answer"])
            r_5050_fu = svc.chat(query_text="giá mà", session_id="g4-5050")
            self.assertIn("RTX 5050", r_5050_fu["answer"])
            self.assertIn("đ", r_5050_fu["answer"])
            self.assertNotIn("1660 Ti", r_5050_fu["answer"])
            self.assertNotIn("là 130W", r_5050_fu["answer"])
            r_5050_dir = svc.chat(query_text="giá của 5050", session_id="g4-5050")
            self.assertIn("RTX 5050", r_5050_dir["answer"])
            self.assertIn("tra cứu", r_5050_dir["answer"])
            self.assertNotIn("là 130W", r_5050_dir["answer"])

            r_cpu_p = svc.public_chat(query_text="giá i5-14400F bao nhiêu?")
            self.assertIn("14400F", r_cpu_p["answer"])
            self.assertIn("tra cứu", r_cpu_p["answer"])

            r_ssd_p = svc.public_chat(query_text="giá SSD Samsung 990 PRO")
            self.assertIn("990 PRO", r_ssd_p["answer"])
            self.assertIn("đ", r_ssd_p["answer"])

            r_psu_p = svc.public_chat(query_text="giá nguồn 850W")
            self.assertIn("850W", r_psu_p["answer"])
            self.assertIn("đ", r_psu_p["answer"])

            r_miss_p = svc.public_chat(query_text="giá RTX 6090 bao nhiêu?")
            self.assertIn("không có `rtx 6090`", r_miss_p["answer"].lower())
            self.assertIn("chưa ra mắt chính thức", r_miss_p["answer"].lower())
            self.assertEqual(r_miss_p["citations"], [])

            # 6c. Exact non-Ti GPU matching, comparison follow-ups, KB entries, iGPU, sales & vague prompts
            r_cmp = svc.public_chat(query_text="so sánh RTX 5070 và RX 9070 XT", session_id="g5-cmp")
            self.assertIn("RTX 5070", r_cmp["answer"])
            self.assertNotIn("RTX 5070 Ti", r_cmp["answer"])
            self.assertIn("RX 9070 XT** nhiều hơn `4GB` VRAM", r_cmp["answer"])
            self.assertIn("RTX 5070** tiết kiệm điện hơn", r_cmp["answer"])
            r_cmp_fu = svc.public_chat(query_text="con nào rẻ hơn", session_id="g5-cmp")
            self.assertIn("RX 9070 XT", r_cmp_fu["answer"])
            self.assertIn("rẻ hơn", r_cmp_fu["answer"])

            r_cmp_unk = svc.public_chat(query_text="so sánh RTX 5090 và RTX 6090", session_id="g5-cmp-unk")
            self.assertIn("chưa ra mắt chính thức", r_cmp_unk["answer"].lower())
            self.assertEqual(r_cmp_unk["citations"], [])

            r_psu_4070 = svc.public_chat(query_text="nguồn 650W có chạy nổi RTX 4070 không", session_id="g5-psu1")
            self.assertIn("ĐỦ CÔNG SUẤT", r_psu_4070["answer"])
            r_psu_5090 = svc.public_chat(query_text="nguồn 550w chạy rtx 5090 được không", session_id="g5-psu2")
            self.assertIn("CHƯA ĐẠT KHUYẾN NGHỊ", r_psu_5090["answer"])

            r_aio_p = svc.public_chat(query_text="giá tản nhiệt AIO 360", session_id="g5-aio-p")
            self.assertIn("360", r_aio_p["answer"])
            self.assertIn("đ", r_aio_p["answer"])
            r_i3_p = svc.public_chat(query_text="i3-12100 giá", session_id="g5-i3-p")
            self.assertIn("12100", r_i3_p["answer"])
            self.assertIn("đ", r_i3_p["answer"])

            r_imp1 = svc.public_chat(query_text="RTX 5050 có thông số sao?", session_id="g5-imp")
            self.assertIn("130W", r_imp1["answer"])
            r_imp2 = svc.public_chat(query_text="nguồn bao nhiêu W thì chạy nổi?", session_id="g5-imp")
            self.assertIn("550W", r_imp2["answer"])
            r_imp3 = svc.public_chat(query_text="vỏ case 300mm lắp vừa không?", session_id="g5-imp")
            self.assertIn("300mm", r_imp3["answer"])

            self.assertIn("xmp", svc.public_chat(query_text="XMP là gì", session_id="g5-kb")["answer"].lower())
            self.assertIn("tương thích ngược", svc.public_chat(query_text="SSD gen4 và gen5 khác gì", session_id="g5-kb")["answer"].lower())
            self.assertIn("2230", svc.public_chat(query_text="M.2 2230 khác 2280 thế nào", session_id="g5-kb")["answer"].lower())
            self.assertIn("32gb", svc.public_chat(query_text="nên mua 16GB hay 32GB RAM", session_id="g5-kb")["answer"].lower())
            self.assertIn("vram", svc.public_chat(query_text="VRAM 8GB có đủ năm 2026 không", session_id="g5-kb")["answer"].lower())

            self.assertIn("Không", svc.public_chat(query_text="i5-12400F có iGPU không", session_id="g5-igpu")["answer"])
            self.assertIn("Có", svc.public_chat(query_text="Ryzen 5 5600GT có iGPU không", session_id="g5-igpu")["answer"])

            self.assertIn("hshop.vn", svc.public_chat(query_text="Jetson Orin Nano giá bao nhiêu", session_id="g5-iot")["answer"])
            r_pi = svc.public_chat(query_text="Raspberry Pi 5 có gì", session_id="g5-iot")
            self.assertIn("Raspberry Pi", r_pi["answer"])

            self.assertIn("sập nguồn", svc.public_chat(query_text="máy tự tắt khi chơi game", session_id="g5-trbl")["answer"].lower())
            self.assertIn("thermal throttling", svc.public_chat(query_text="CPU nóng 95 độ", session_id="g5-trbl")["answer"].lower())

            r_sale = svc.public_chat(query_text="bán cho tôi 1 cái RTX 5090", session_id="g5-sale")
            self.assertIn("không trực tiếp bán hàng", r_sale["answer"])
            r_war = svc.public_chat(query_text="có bảo hành không", session_id="g5-sale")
            self.assertIn("bảo hành", r_war["answer"].lower())

            r_vague = svc.public_chat(query_text="giá", session_id="g5-vague")
            self.assertIn("linh kiện", r_vague["answer"].lower())

            blur_p = PROJECT_ROOT / "data/train_val_router/images/blur_pcb_000.png"
            self.assertIn("hơi mờ", svc.public_chat(query_text="card gì đây", image_bytes=blur_p.read_bytes(), image_filename="blur_pcb_000.png")["answer"])
            g4 = [
                ("RTX 6090 khi nào ra mắt?", "RTX 6090"),
                ("Giá thực tế RAM DDR5 32GB 6000 hôm nay bao nhiêu?", "DDR5"),
                ("máy tui bật lên quạt quay vù vù mà màn hình đen thui", "EZ Debug LED"),
                ("bật máy không lên điện chút nào quạt không quay", "POWER SW"),
                ("RAM DDR4 và DDR5 có lắp lẫn được không?", "Không thể lắp lẫn"),
                ("Phân bổ ngân sách build PC chơi game sao cho hợp lý?", "40–50%"),
                ("Cách nấu phở bò ngon nhất?", "chưa có thông tin chính xác"),
                ("Hôm nay thời tiết Hà Nội sao?", "chưa có thông tin chính xác"),
                ("Dự đoán tỷ số bóng đá tối nay?", "chưa có thông tin chính xác"),
            ]
            for q, expected in g4:
                self.assertIn(expected.lower(), svc.public_chat(query_text=q)["answer"].lower(), f"G4 failed for {q}")

            # Verify 3-layer telemetry stored cleanly
            telem = svc.telemetry()
            self.assertGreaterEqual(telem["total_requests"], 30)
            self.assertIn("rewritten_query", telem["recent_traces"][0])
            self.assertIn("context_source", telem["recent_traces"][0])
        finally:
            svc.close()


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


class TestContextContinuityDomainFilterIoTAndSidebar(unittest.TestCase):
    def test_exact_5090_continuity_domain_filter_iot_kb_and_ram_sessions(self) -> None:
        import urllib.request
        from src.app.domain_filter import classify_domain

        # 1. Dedicated PC & IoT domain filter verification
        self.assertEqual(classify_domain("giá 5090").domain, "IN_DOMAIN_PC")
        self.assertEqual(classify_domain("lắp PC xong không có Wi-Fi").domain, "IN_DOMAIN_PC")
        self.assertEqual(classify_domain("chọn bàn phím cơ switch nào gõ êm làm việc?").domain, "IN_DOMAIN_PC")
        self.assertEqual(classify_domain("mình chưa biết gì về IoT muốn làm mạch tưới cây").domain, "IN_DOMAIN_IOT")
        self.assertEqual(classify_domain("cảm biến siêu âm HC-SR04 nối ESP32").domain, "IN_DOMAIN_IOT")
        self.assertEqual(classify_domain("cái tối ưu nhất", has_active_context=True, last_domain="IN_DOMAIN_PC").domain, "CONTEXTUAL_FOLLOWUP")
        self.assertEqual(classify_domain("build cái tối ưu nhất", has_active_context=True, last_domain="IN_DOMAIN_PC").domain, "IN_DOMAIN_PC")
        self.assertEqual(classify_domain("viết bài văn tả con mèo", has_active_context=True, last_domain="IN_DOMAIN_PC").domain, "OUT_OF_DOMAIN")
        self.assertEqual(classify_domain("thời tiết hôm nay sao").domain, "OUT_OF_DOMAIN")

        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            # 2. Exact user 5090 multi-turn replay -> NEVER drops back to RTX 5060!
            r1 = svc.public_chat(query_text="giá 5090", session_id="u-5090")
            self.assertIn("RTX 5090", r1["answer"])

            r2 = svc.public_chat(query_text="build một bộ pc", session_id="u-5090")
            self.assertIn("RTX 5090", r2["answer"])
            self.assertIn("hỏi thêm", r2["answer"].lower())

            r3 = svc.public_chat(query_text="build cái tối ưu nhất", session_id="u-5090")
            self.assertIn("RTX 5090", r3["answer"])
            self.assertNotIn("RTX 5060", r3["answer"])
            self.assertIn("1000W", r3["answer"])
            self.assertIn("5/5 Đạt", r3["answer"])

            r4 = svc.public_chat(query_text="build 1 bộ cho 5090", session_id="u-5090-direct")
            self.assertIn("RTX 5090", r4["answer"])
            self.assertNotIn("RTX 5060", r4["answer"])
            self.assertIn("5/5 Đạt", r4["answer"])

            r4_psu = svc.public_chat(query_text="nguồn trong bộ trên có đủ chạy không?", session_id="u-5090-direct")
            self.assertIn("W", r4_psu["answer"])

            # Conflicting small budget overrides prior 5090 focus instead of locking 70tr GPU
            svc.public_chat(query_text="giá 5090", session_id="u-5090-small")
            r_small = svc.public_chat(query_text="build pc 10 triệu chơi game nhẹ, chốt luôn", session_id="u-5090-small")
            self.assertNotIn("RTX 5090", r_small["answer"])
            self.assertIn("5/5 Đạt", r_small["answer"])

            # 3. Beginner PC & IoT playbook entries + out-of-catalog open QA + OOD mid-chat
            kb_checks = [
                ("lắp PC xong không có wifi thì làm sao?", "ax210"),
                ("chọn màn hình nào cho RTX 5060?", "144hz"),
                ("dùng PC có cần bộ lưu điện UPS không?", "pure sine wave"),
                ("máy mới lắp bật lên kêu bíp bíp không lên hình", "bíp"),
                ("mới học IoT nên chọn ESP32 hay Arduino?", "esp32"),
                ("muốn làm mạch tưới cây tự động IoT cần mua những gì?", "breadboard"),
                ("cắm ESP32 vào máy tính không nhận cổng COM", "ch340"),
                ("mạch ESP32 bật Wi-Fi bị tự reset brownout", "common gnd"),
                ("nối dây cảm biến I2C và UART thế nào?", "sda"),
                ("cài hệ điều hành cho Raspberry Pi 5 cần nguồn bao nhiêu?", "5v - 5a"),
                ("chọn bàn phím cơ switch nào gõ êm làm việc?", "linear"),
                ("cảm biến siêu âm HC-SR04 nối ESP32 lưu ý điện áp gì?", "3.3v"),
            ]
            for q, expected in kb_checks:
                ans = svc.public_chat(query_text=q, session_id="u-kb-all")["answer"].lower()
                self.assertIn(expected, ans, f"Missing '{expected}' for: {q}")

            self.assertIn("chưa có thông tin chính xác", svc.public_chat(query_text="viết bài văn tả con mèo", session_id="u-5090")["answer"].lower())

            # 4. In-memory UI sidebar session endpoints (RAM-only, cleared on close())
            sessions_before = svc.list_public_sessions()
            self.assertTrue(any(s["session_id"] == "u-5090" for s in sessions_before))
            hist = svc.get_public_session("u-5090")
            self.assertIsNotNone(hist)
            self.assertGreaterEqual(len(hist["messages"]), 6)

            server, srv_svc, _ = create_standalone_server(host="127.0.0.1", port=0, mode="local_verify", portal="all")
            try:
                th = threading.Thread(target=server.serve_forever, daemon=True)
                th.start()
                port = server.server_address[1]
                base = f"http://127.0.0.1:{port}"

                # Chat in two separate sessions over HTTP
                for sid, msg in (("sb-a", "giá 5090"), ("sb-b", "mới học IoT nên chọn ESP32 hay Arduino?")):
                    req = urllib.request.Request(
                        f"{base}/api/v1/chat",
                        data=json.dumps({"query_text": msg, "session_id": sid}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        self.assertEqual(resp.status, 200)

                with urllib.request.urlopen(f"{base}/api/v1/sessions", timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    sb_data = json.loads(resp.read().decode("utf-8"))
                    sids = {s["session_id"] for s in sb_data["sessions"]}
                    self.assertIn("sb-a", sids)
                    self.assertIn("sb-b", sids)

                with urllib.request.urlopen(f"{base}/api/v1/sessions/sb-a", timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    one = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(one["session"]["messages"]), 2)

                del_req = urllib.request.Request(f"{base}/api/v1/sessions/sb-b", method="DELETE")
                with urllib.request.urlopen(del_req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertTrue(json.loads(resp.read().decode("utf-8"))["deleted"])

                with urllib.request.urlopen(f"{base}/api/v1/sessions", timeout=10) as resp:
                    sids_after = {s["session_id"] for s in json.loads(resp.read().decode("utf-8"))["sessions"]}
                    self.assertNotIn("sb-b", sids_after)
                    self.assertIn("sb-a", sids_after)

                # Closing server wipes RAM-only history completely
                srv_svc.close()
                self.assertEqual(srv_svc.list_public_sessions(), [])
            finally:
                server.shutdown()
                server.server_close()
                srv_svc.close()
        finally:
            svc.close()


class TestScreenshotDdr5CritiqueAndModernBuilds(unittest.TestCase):
    """Regression tests for screenshot DDR5/DDR6 critique, modern flagship defaults, swaps & amnesia guard."""

    def test_screenshot_replay_ddr5_critique_swaps_and_amnesia_guard(self) -> None:
        from src.app.smart_advisor import self_check_llm_answer

        # 1. Amnesia & unit-hallucination guard
        self.assertEqual(
            self_check_llm_answer(
                "Chào bạn! Bạn có thể cho biết thêm về nhu cầu sử dụng của mình không? "
                "Tôi sẽ giúp bạn xây dựng một cấu hình phù hợp hơn nữa."
            ),
            "",
        )
        self.assertEqual(self_check_llm_answer("Giá của NVIDIA RTX 5050 là 130W."), "")
        self.assertEqual(
            self_check_llm_answer("Chào bạn! Chuẩn DDR5 đạt băng thông cao hơn DDR4.", has_prior_turns=True),
            "Chuẩn DDR5 đạt băng thông cao hơn DDR4.",
        )

        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            # 2. Exact screenshot flow: giá 5090 -> build một bộ pc -> build cái tối ưu nhất -> DDR5/6 critique
            svc.public_chat(query_text="giá 5090", session_id="ss-5090")
            svc.public_chat(query_text="build một bộ pc", session_id="ss-5090")
            r_opt = svc.public_chat(query_text="build cái tối ưu nhất", session_id="ss-5090")
            ans_opt = r_opt["answer"]
            self.assertIn("RTX 5090", ans_opt)
            self.assertIn("DDR5", ans_opt)
            self.assertNotIn("DDR4", ans_opt)
            self.assertIn("360", ans_opt)
            self.assertNotIn("A13 240", ans_opt)
            self.assertFalse(any("Nâng RAM lên 32GB" in s for s in r_opt.get("suggestions", [])))

            r_crit = svc.public_chat(
                query_text="sao k lấy ram ddr 5 hay 6 gì đó lấy ram đời cũ v",
                session_id="ss-5090",
            )
            ans_crit = r_crit["answer"]
            self.assertNotIn("cho biết thêm về nhu cầu", ans_crit.lower())
            self.assertIn("DDR5", ans_crit)
            self.assertIn("DDR6", ans_crit)
            self.assertIn("GDDR7", ans_crit)

            # 3. Whole-build rationale & AMD swap on RTX 5090 build must keep RTX 5090 + DDR5
            r_why = svc.public_chat(
                query_text="Giải thích lý do chọn từng linh kiện trong cấu hình này",
                session_id="ss-5090",
            )
            self.assertIn("RTX 5090", r_why["answer"])
            self.assertIn("Chống nghẽn cổ chai", r_why["answer"])

            r_amd = svc.public_chat(
                query_text="Đổi sang nền tảng CPU AMD cho cấu hình này đi",
                session_id="ss-5090",
            )
            self.assertIn("RTX 5090", r_amd["answer"])
            self.assertIn("Ryzen", r_amd["answer"])
            self.assertIn("AM5", r_amd["answer"])
            self.assertIn("DDR5", r_amd["answer"])

            # 4. Tight 15tr DDR4 build + DDR5/6 critique -> explains DDR6 & upgrades active build to DDR5
            r_15 = svc.public_chat(
                query_text="Tầm 15 triệu chơi game Full HD, ưu tiên Intel, mua mới 100%, chốt luôn",
                session_id="ss-15tr",
            )
            self.assertIn("DDR4", r_15["answer"])
            r_15_up = svc.public_chat(
                query_text="sao k lấy ram ddr 5 hay 6 gì đó lấy ram đời cũ v",
                session_id="ss-15tr",
            )
            self.assertIn("DDR6", r_15_up["answer"])
            self.assertIn("RAM `DDR5` (32GB) / khe `DDR5`", r_15_up["answer"])
            self.assertNotIn("0 đ (Đã có sẵn)", r_15_up["answer"])
            self.assertIn("VRAM **`GDDR6`**", r_15_up["answer"])

            # Cooler & SSD swaps on active build
            r_ssd = svc.public_chat(query_text="nâng ổ cứng SSD lên 2TB cho cấu hình này", session_id="ss-15tr")
            self.assertTrue("2TB" in r_ssd["answer"] or "2000GB" in r_ssd["answer"])
            r_air = svc.public_chat(query_text="đổi sang tản khí đi", session_id="ss-5090")
            self.assertIn("RTX 5090", r_air["answer"])
            self.assertIn("5/5 Đạt", r_air["answer"])

            # 5. Playbook consultation must NOT clobber GPU focus_series or leak snake_case into sidebar
            svc.public_chat(query_text="giá RTX 5060", session_id="ss-focus")
            svc.public_chat(query_text="lắp PC xong cắm dây màn hình vào đâu?", session_id="ss-focus")
            r_psu_fu = svc.public_chat(query_text="nguồn 550W chạy được không?", session_id="ss-focus")
            self.assertIn("5060", r_psu_fu["answer"])
            for s_meta in svc.list_public_sessions():
                f_ser = str(s_meta.get("last_focus_series") or "")
                self.assertFalse("_" in f_ser and f_ser == f_ser.lower(), f"Leaked slug focus: {f_ser}")
        finally:
            svc.close()


class TestModernStreamingCatalogSecurityAndFastApiParity(unittest.TestCase):
    """Verifies SSE streaming, catalog inspector API, web TTL cache, sTR5/420mm parsing, auth rate-limit & FastAPI parity."""

    def test_catalog_completeness_sse_streaming_security_and_fastapi_parity(self) -> None:
        import urllib.error
        import urllib.request
        from src.app.auth import AdminAuthManager
        from src.app.standalone_server import create_standalone_server
        from src.app.web_search import LiveWebSearcher, WebSearchResult

        # 1. AdminAuthManager brute-force rate limiter
        auth_mgr = AdminAuthManager(username="admin", password="Secret@123", max_failed_attempts=3, rate_window_seconds=60)
        for _ in range(3):
            ok, code, _ = auth_mgr.authenticate_detailed("admin", "wrong", client_id="10.0.0.9")
            self.assertFalse(ok)
            self.assertEqual(code, "INVALID_PASSWORD")
        ok4, code4, msg4 = auth_mgr.authenticate_detailed("admin", "Secret@123", client_id="10.0.0.9")
        self.assertFalse(ok4)
        self.assertEqual(code4, "TOO_MANY_ATTEMPTS")
        self.assertIn("quá nhiều lần", msg4)
        # Separate IP is unaffected
        ok_other, _, _ = auth_mgr.authenticate_detailed("admin", "Secret@123", client_id="10.0.0.10")
        self.assertTrue(ok_other)

        # 2. LiveWebSearcher TTL cache avoids duplicate network calls & clears cleanly
        ws = LiveWebSearcher(cache_ttl_s=300.0)
        fetch_calls = 0

        def _fake_fetch(_ep: str, _q: str):
            nonlocal fetch_calls
            fetch_calls += 1
            return [WebSearchResult(title="RTX 5090 GearVN", url="https://gearvn.com/rtx-5090", snippet="75tr", domain="gearvn.com")]

        ws._fetch_endpoint = _fake_fetch  # type: ignore[method-assign]
        self.assertEqual(len(ws.search("RTX 5090")), 1)
        self.assertEqual(len(ws.search("rtx 5090")), 1)
        self.assertEqual(fetch_calls, 1)
        ws.clear_cache()
        self.assertEqual(len(ws.search("RTX 5090")), 1)
        self.assertEqual(fetch_calls, 2)

        # 3. Standalone HTTP server: 100% socket coverage, SSE stream, Catalog API, Security headers, bulk session clear
        server, svc, _ = create_standalone_server(
            host="127.0.0.1",
            port=0,
            mode="local_verify",
            portal="all",
            admin_username="admin",
            admin_password="TestPass@2026",
        )
        svc.advisor.enable_web_search = False
        try:
            # All 1,650 CPUs and Mainboards must have non-empty sockets (including Threadripper sTR5 / TRX50)
            for cpu_item in svc.advisor.catalog.by_category["CPU"]:
                self.assertTrue(cpu_item.socket, f"CPU missing socket: {cpu_item.product_name}")
            for mb_item in svc.advisor.catalog.by_category["Mainboard"]:
                self.assertTrue(mb_item.socket, f"Mainboard missing socket: {mb_item.product_name}")
            hedt_solve = svc.advisor._solve_pc_build("build workstation Threadripper 7980X TRX50")
            self.assertEqual(hedt_solve["parts"]["CPU"].socket, "STR5")
            self.assertEqual(hedt_solve["parts"]["Mainboard"].socket, "STR5")

            # 420mm radiator parsed accurately as 420mm (not 360mm)
            lf420 = [c for c in svc.advisor.catalog.by_category["Cooling"] if "420" in c.product_name]
            if lf420:
                self.assertEqual(lf420[0].rad_size_mm, 420)

            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"

            # Catalog search & single-item datasheet lookup + Security headers
            with urllib.request.urlopen(f"{base}/api/v1/catalog?q=5090&limit=5", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(resp.headers.get("X-Frame-Options"), "SAMEORIGIN")
                cat_list = json.loads(resp.read().decode("utf-8"))["items"]
                self.assertGreaterEqual(len(cat_list), 1)
                first_doc_id = cat_list[0]["doc_id"]

            with urllib.request.urlopen(f"{base}/api/v1/catalog/{first_doc_id}", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                item_detail = json.loads(resp.read().decode("utf-8"))["item"]
                self.assertEqual(item_detail["doc_id"], first_doc_id)
                self.assertIn("specs", item_detail)
                self.assertIn("đ", item_detail["est_price_formatted"])

            # Malformed JSON returns 400 cleanly without crashing
            bad_req = urllib.request.Request(
                f"{base}/api/v1/chat",
                data=b"{broken-json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as cm_bad:
                urllib.request.urlopen(bad_req, timeout=10)
            self.assertEqual(cm_bad.exception.code, 400)
            cm_bad.exception.close()

            # SSE streaming endpoint yields status -> delta -> done and stores session
            sse_req = urllib.request.Request(
                f"{base}/api/v1/chat/stream",
                data=json.dumps({"query_text": "giá RTX 5090", "session_id": "sse-1"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(sse_req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                sse_raw = resp.read().decode("utf-8")
                self.assertIn("event: status", sse_raw)
                self.assertIn("event: delta", sse_raw)
                self.assertIn("event: done", sse_raw)
                self.assertIn("RTX 5090", sse_raw)

            # Telemetry includes P50/P95 and context_source_counts
            tel = svc.telemetry()
            self.assertIn("p50_total_ms", tel)
            self.assertIn("p95_total_ms", tel)
            self.assertIn("context_source_counts", tel)

            # Bulk session clear via DELETE /api/v1/sessions
            del_all = urllib.request.Request(f"{base}/api/v1/sessions", method="DELETE")
            with urllib.request.urlopen(del_all, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                self.assertGreaterEqual(json.loads(resp.read().decode("utf-8"))["cleared"], 1)
            self.assertEqual(svc.list_public_sessions(), [])
        finally:
            server.shutdown()
            server.server_close()
            svc.close()

        # 4. FastAPI create_app() endpoint parity check
        try:
            from src.app.api import create_app

            fapp = create_app(mode="local_verify")
            try:
                route_paths = {getattr(r, "path", "") for r in fapp.routes}
                for expected_path in (
                    "/api/v1/chat",
                    "/api/v1/chat/stream",
                    "/api/v1/sessions",
                    "/api/v1/sessions/{session_id}",
                    "/api/v1/catalog",
                    "/api/v1/catalog/{item_id}",
                ):
                    self.assertIn(expected_path, route_paths)
            finally:
                fapp.state.service.close()
        except ImportError:
            pass


class TestGpuRankingSwapAmdCostSavingAndDeepMultiTurn(unittest.TestCase):
    """Covers exact user transcript bugs (pub-mx5p8xe7-mefj) & 12-turn context continuity."""

    def test_ranking_superlatives_gpu_swaps_amd_cost_saving_and_12_turn_continuity(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify")
        svc.advisor.enable_web_search = False
        try:
            # Standalone superlatives across categories
            r_cpu = svc.public_chat(query_text="cpu nào mạnh nhất hiện nay", session_id="rank-cpu")["answer"]
            self.assertNotIn("chưa có thông tin chính xác", r_cpu)
            self.assertTrue("Ryzen 9 9950X3D" in r_cpu or "Core Ultra 9 285K" in r_cpu)

            r_cheap = svc.public_chat(query_text="card nào rẻ nhất hiện nay", session_id="rank-cheap")["answer"]
            self.assertNotIn("chưa có thông tin chính xác", r_cheap)
            self.assertIn("RX 6600", r_cheap)

            r_ssd = svc.public_chat(query_text="ổ cứng ssd nào nhanh nhất", session_id="rank-ssd")["answer"]
            self.assertNotIn("chưa có thông tin chính xác", r_ssd)
            self.assertIn("PCIe 5.0", r_ssd)

            # Continuous 12-turn session replaying pub-mx5p8xe7-mefj + repeated follow-ups
            sid = "pub-mx5p8xe7-replay"

            # Turn 1: "card mạnh nhất hiện nay" -> ranked table with RTX 5090 & AMD flagships
            t1 = svc.public_chat(query_text="card mạnh nhất hiện nay", session_id=sid)
            self.assertNotIn("chưa có thông tin chính xác", t1["answer"])
            self.assertIn("RTX 5090", t1["answer"])
            self.assertIn("RX 7900 XTX", t1["answer"])
            self.assertIn("RX 9070 XT", t1["answer"])

            # Turn 2: Follow-up vendor ranking "thế bên AMD thì card nào mạnh nhất?"
            t2 = svc.public_chat(query_text="thế bên AMD thì card nào mạnh nhất?", session_id=sid)
            self.assertIn("RX 7900 XTX", t2["answer"])
            self.assertIn("RX 9070 XT", t2["answer"])

            # Turn 3: "giá 5090"
            t3 = svc.public_chat(query_text="giá 5090", session_id=sid)
            self.assertIn("Giá niêm yết", t3["answer"])
            self.assertIn("https://", t3["answer"])

            # Turn 4: "build một máy bằng card trên" -> intake remembers RTX 5090
            t4 = svc.public_chat(query_text="build một máy bằng card trên", session_id=sid)
            self.assertIn("RTX 5090", t4["answer"])

            # Turn 5: "cấu hình tốt nhất" -> Core Ultra 9 285K + RTX 5090 (~130.25tr)
            t5 = svc.public_chat(query_text="cấu hình tốt nhất", session_id=sid)
            self.assertIn("Core Ultra 9 285K", t5["answer"])
            self.assertIn("RTX 5090", t5["answer"])
            st5 = svc.advisor.memory.get_state(sid).active_build
            self.assertIsNotNone(st5)
            total_5090 = sum(p.est_price_vnd for p in st5["parts"].values())

            # Turn 6: "chuyển sang card khác" -> MUST NOT keep RTX 5090! Steps down to RTX 5080
            t6 = svc.public_chat(query_text="chuyển sang card khác", session_id=sid)
            st6 = svc.advisor.memory.get_state(sid).active_build
            self.assertNotEqual(st6["parts"]["GPU"].gpu_series, "RTX 5090")
            self.assertEqual(st6["parts"]["GPU"].gpu_series, "RTX 5080")
            self.assertIn("Core Ultra 9 285K", t6["answer"])
            total_5080 = sum(p.est_price_vnd for p in st6["parts"].values())
            self.assertLess(total_5080, total_5090 - 40_000_000)

            # Turn 7: "đổi card sang amd để tiết kiệm chi phí" -> GPU becomes AMD RX 9070 XT, CPU stays Intel!
            t7 = svc.public_chat(query_text="đổi card sang amd để tiết kiệm chi phí", session_id=sid)
            st7 = svc.advisor.memory.get_state(sid).active_build
            self.assertTrue(st7["parts"]["GPU"].gpu_series.startswith("RX"))
            self.assertEqual(st7["parts"]["GPU"].gpu_series, "RX 9070 XT")
            self.assertEqual(st7["parts"]["CPU"].platform, "intel")
            self.assertIn("Core Ultra 9 285K", t7["answer"])
            total_rx9070xt = sum(p.est_price_vnd for p in st7["parts"].values())
            self.assertLess(total_rx9070xt, total_5080 - 10_000_000)

            # Turn 8: "so với card cũ vừa nãy thì yếu hơn nhiều không?" -> compares RX 9070 XT vs RTX 5080, keeps build!
            t8 = svc.public_chat(query_text="so với card cũ vừa nãy thì yếu hơn nhiều không?", session_id=sid)
            self.assertIn("RX 9070 XT", t8["answer"])
            self.assertIn("RTX 5080", t8["answer"])
            self.assertEqual(svc.advisor.memory.get_state(sid).active_build["parts"]["GPU"].gpu_series, "RX 9070 XT")

            # Turn 9: "đổi card sang AMD rẻ hơn nữa đi" -> steps down to a cheaper AMD RX card (e.g. RX 7800 XT)
            t9 = svc.public_chat(query_text="đổi card sang AMD rẻ hơn nữa đi", session_id=sid)
            st9 = svc.advisor.memory.get_state(sid).active_build
            self.assertTrue(st9["parts"]["GPU"].gpu_series.startswith("RX"))
            self.assertLess(st9["parts"]["GPU"].est_price_vnd, st7["parts"]["GPU"].est_price_vnd)
            total_cheaper_amd = sum(p.est_price_vnd for p in st9["parts"].values())
            self.assertLess(total_cheaper_amd, total_rx9070xt)

            # Turn 10: "hạ luôn CPU và RAM cho cân đối chi phí" -> keeps AMD RX GPU, steps down CPU & 64GB -> 32GB DDR5
            gpu_before_t10 = st9["parts"]["GPU"].gpu_series
            t10 = svc.public_chat(query_text="hạ luôn CPU và RAM cho cân đối chi phí", session_id=sid)
            st10 = svc.advisor.memory.get_state(sid).active_build
            self.assertEqual(st10["parts"]["GPU"].gpu_series, gpu_before_t10)
            self.assertEqual(st10["parts"]["RAM"].capacity_gb, 32)
            self.assertEqual(st10["parts"]["RAM"].ram_type, "DDR5")
            self.assertLess(sum(p.est_price_vnd for p in st10["parts"].values()), total_cheaper_amd - 8_000_000)
            self.assertIn(gpu_before_t10, t10["answer"])

            # Turn 11: "đổi sang RTX 5070" -> swaps GPU to RTX 5070 in the active build
            t11 = svc.public_chat(query_text="đổi sang RTX 5070", session_id=sid)
            st11 = svc.advisor.memory.get_state(sid).active_build
            self.assertEqual(st11["parts"]["GPU"].gpu_series, "RTX 5070")
            self.assertIn("RTX 5070", t11["answer"])

            # Turn 12: "nguồn trong bộ này đủ chạy không?" -> answers grounded in the updated RTX 5070 build
            t12 = svc.public_chat(query_text="nguồn trong bộ này đủ chạy không?", session_id=sid)
            self.assertIn("RTX 5070", t12["answer"])
            self.assertIn(f"{st11['parts']['PSU'].psu_wattage}W", t12["answer"])

            # Direct check: RTX 5090 build -> "đổi card sang amd để tiết kiệm chi phí" -> CPU AMD platform swap
            sid2 = "direct-5090-to-amd-gpu"
            svc.public_chat(query_text="build 1 bộ cho RTX 5090 cấu hình tốt nhất", session_id=sid2)
            d1 = svc.public_chat(query_text="đổi card sang amd để tiết kiệm chi phí", session_id=sid2)
            ab_d1 = svc.advisor.memory.get_state(sid2).active_build
            self.assertEqual(ab_d1["parts"]["GPU"].gpu_series, "RX 9070 XT")
            self.assertEqual(ab_d1["parts"]["CPU"].platform, "intel")
            self.assertIn("RX 9070 XT", d1["answer"])

            # Now explicitly switch CPU platform to AMD while keeping RX 9070 XT!
            d2 = svc.public_chat(query_text="Đổi sang nền tảng CPU AMD cho cấu hình này đi", session_id=sid2)
            ab_d2 = svc.advisor.memory.get_state(sid2).active_build
            self.assertEqual(ab_d2["parts"]["CPU"].platform, "amd")
            self.assertEqual(ab_d2["parts"]["GPU"].gpu_series, "RX 9070 XT")
            self.assertIn("Ryzen", d2["answer"])

            # Verify E:-drive centralized storage config & zero-wait warmup_all()
            import os
            import tempfile

            st_cfg = svc.storage_config
            self.assertTrue(str(st_cfg.root_dir).lower().startswith("e:"))
            self.assertEqual(os.environ.get("HF_HOME"), str(st_cfg.hf_cache_dir))
            self.assertEqual(tempfile.gettempdir().lower(), str(st_cfg.temp_dir).lower())
            self.assertTrue((st_cfg.vncorenlp_dir / "VnCoreNLP-1.2.jar").is_file())

            w_rep = svc.warmup_all(preload_stt=False, preload_gpu_llm=False)
            self.assertTrue(w_rep["warmed_up"])
            self.assertEqual(w_rep["stages"]["catalog_and_rag"]["products"], len(svc.advisor.catalog.products))
            self.assertEqual(w_rep["stages"]["router_and_blur"]["status"], "ready")
        finally:
            svc.close()

    def test_memory_bounds_shared_indexes_and_ingress_downscale(self) -> None:
        from io import BytesIO
        from PIL import Image, ImageDraw
        from src.app import gpu_image_search
        from src.app.service import InvalidImageError
        from src.app.smart_advisor import ConversationMemory

        # 1. Process-shared read-only retriever, deduplicated chunk lists, and cached catalog
        svc1 = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        svc2 = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            self.assertIs(svc1.retriever, svc2.retriever)
            self.assertIs(svc1.advisor.catalog, svc2.advisor.catalog)
            self.assertIs(svc1.retriever.bm25_index.chunks, svc1.retriever.dense_retriever.chunks)

            # 2. Image ingress downscaling (>1920px accepted cleanly) & >25MP limit still rejected
            buf_ok = BytesIO()
            img_ok = Image.new("RGB", (2400, 1800), (245, 245, 245))
            drw = ImageDraw.Draw(img_ok)
            for x in range(40, 2360, 80):
                drw.line([(x, 40), (x, 1760)], fill=(15, 15, 15), width=4)
            img_ok.save(buf_ok, format="JPEG", quality=85)
            img_ok.close()
            res_ok = svc1.public_chat(
                query_text="Card này loại nào?",
                image_bytes=buf_ok.getvalue(),
                image_filename="large_sample.jpg",
                session_id="mem-img-ok",
            )
            self.assertIn("answer", res_ok)

            buf_big = BytesIO()
            img_big = Image.new("RGB", (6000, 5000), (200, 200, 200))
            img_big.save(buf_big, format="PNG")
            img_big.close()
            with self.assertRaises(InvalidImageError):
                svc1.public_chat(
                    query_text="Card này là gì?",
                    image_bytes=buf_big.getvalue(),
                    image_filename="too_big.png",
                    session_id="mem-img-big",
                )

            # 3. Auxiliary unloads & cache clears work cleanly
            svc1.stt.unload()
            gpu_image_search.clear_cache(include_index=True)
        finally:
            svc1.close()
            svc2.close()

        # 4. Bounded ConversationMemory evicts oldest sessions & caps message history
        mem = ConversationMemory(max_sessions=3, max_messages_per_session=4)
        for idx in range(5):
            sid = f"s-{idx}"
            mem.record_turn(sid, f"q-{idx}", "QA", assistant_preview=f"a-{idx}")
            mem.append_ui_exchange(sid, f"q-{idx}", {"answer": f"a-{idx}", "citations": [], "suggestions": []})
        self.assertLessEqual(len(mem.list_sessions()), 3)
        for turn_i in range(4):
            mem.append_ui_exchange("s-4", f"u-{turn_i}", {"answer": f"bot-{turn_i}", "citations": [], "suggestions": []})
        hist = mem.get_session_history("s-4")
        self.assertIsNotNone(hist)
        self.assertLessEqual(len(hist["messages"]), 4)

    def test_transcript_fixes_swap_5090_to_5080_psu_recommend_and_vram_ask(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            sid = "replay-pub-mxhpwb6u"
            # 1. "ram nhiu" on GPU -> direct VRAM/TDP spec answer
            r_vram = svc.public_chat(
                query_text="VGA ASUS ROG Astral GeForce RTX 5090 32GB GDDR7 BTF Edition ram nhiu",
                session_id=sid,
            )
            self.assertIn("32GB", r_vram["answer"])
            self.assertIn("575W", r_vram["answer"])
            self.assertNotIn("Mình tìm thấy", r_vram["answer"])

            # 2. "tìm kiếm giúp tôi 1 con nguồn phù hợp với con card này" -> recommends >=1000W PSU table, not GPUs
            r_psu = svc.public_chat(
                query_text="tìm kiếm giúp tôi 1 con nguồn phù hợp với con card này",
                session_id=sid,
            )
            self.assertIn("Gợi ý Nguồn (PSU)", r_psu["answer"])
            self.assertIn("1000W", r_psu["answer"])
            self.assertNotIn("Mình tìm thấy", r_psu["answer"])

            # 3. "build opc" -> "đr" -> "chuyển 5090 thành 5080 đi" -> swaps to RTX 5080 (not another RTX 5090)
            svc.public_chat(query_text="build opc", session_id=sid)
            svc.public_chat(query_text="đr", session_id=sid)
            r_swap = svc.public_chat(query_text="chuyển 5090 thành 5080 đi", session_id=sid)
            ab = svc.advisor.memory.get_state(sid).active_build
            self.assertIsNotNone(ab)
            self.assertEqual(ab["parts"]["GPU"].gpu_series, "RTX 5080")
            self.assertIn("RTX 5080", r_swap["answer"])

            # 4. Elliptical pronoun-less follow-ups after GPU focus ("ram nhiu" -> "ý là ram bao nhiu gb" -> "đi nguồn nhiu")
            sid_ell = "replay-pub-mxhr2v5n"
            svc.public_chat(query_text="RTX 5090 giá bao nhiêu?", session_id=sid_ell)
            e1 = svc.public_chat(query_text="ram nhiu", session_id=sid_ell)
            self.assertIn("32GB", e1["answer"])
            self.assertIn("RTX 5090", e1["answer"])
            e2 = svc.public_chat(query_text="ý là ram bao nhiu gb", session_id=sid_ell)
            self.assertIn("32GB", e2["answer"])
            self.assertIn("RTX 5090", e2["answer"])
            e3 = svc.public_chat(query_text="đi nguồn nhiu", session_id=sid_ell)
            self.assertIn("1000W", e3["answer"])
            self.assertNotIn("450W", e3["answer"])
            self.assertNotIn("550W", e3["answer"])
        finally:
            svc.close()

    def test_transcript_pub_mxptp1uz_build_cpu_downgrade_amd_and_ram_32gb(self) -> None:
        svc = MultimodalAssistantService(mode="local_verify", telemetry_path=None, enable_web_search=False)
        try:
            sid = "replay-pub-mxptp1uz-hmpc"
            # 1. Price lookups followed by "lam 1 pc 5070" must build PC directly (not just list GPU models)
            svc.public_chat(query_text="gia 5080", session_id=sid)
            svc.public_chat(query_text="gia 5070", session_id=sid)
            svc.public_chat(query_text="gia 5090", session_id=sid)

            r_build5070 = svc.public_chat(query_text="lam 1 pc 5070", session_id=sid)
            ab5070 = svc.advisor.memory.get_state(sid).active_build
            self.assertIsNotNone(ab5070)
            self.assertEqual(ab5070["parts"]["GPU"].gpu_series, "RTX 5070")
            self.assertIn("Bảng Cấu hình Chi tiết", r_build5070["answer"])
            self.assertNotIn("Mình tìm thấy", r_build5070["answer"])

            # 2. Switch focus to 5080 and build
            svc.public_chat(query_text="5080 thi sao", session_id=sid)
            r_build5080 = svc.public_chat(query_text="len cau hinh cho con nay", session_id=sid)
            ab5080 = svc.advisor.memory.get_state(sid).active_build
            self.assertIsNotNone(ab5080)
            self.assertEqual(ab5080["parts"]["GPU"].gpu_series, "RTX 5080")
            cpu_before_down = ab5080["parts"]["CPU"]
            self.assertIn("RTX 5080", r_build5080["answer"])

            # 3. "giam chip xuong" -> must downgrade CPU in active RTX 5080 build (never fallback to RX 6600!)
            r_down_cpu = svc.public_chat(query_text="giam chip xuong", session_id=sid)
            ab_down = svc.advisor.memory.get_state(sid).active_build
            self.assertEqual(ab_down["parts"]["GPU"].gpu_series, "RTX 5080")
            self.assertLess(ab_down["parts"]["CPU"].est_price_vnd, cpu_before_down.est_price_vnd)
            self.assertNotIn("RX 6600", r_down_cpu["answer"])
            self.assertNotIn("chủ đề mở rộng", r_down_cpu["answer"])
            self.assertNotIn("vượt trần", r_down_cpu["answer"])

            # 4. "giam chip doi qua amd" -> must switch CPU platform to AMD on RTX 5080 (never RTX 5090 catalog filter!)
            r_amd = svc.public_chat(query_text="giam chip doi qua amd", session_id=sid)
            ab_amd = svc.advisor.memory.get_state(sid).active_build
            self.assertEqual(ab_amd["parts"]["GPU"].gpu_series, "RTX 5080")
            self.assertEqual(ab_amd["parts"]["CPU"].platform, "amd")
            self.assertNotIn("RTX 5090", r_amd["answer"])
            self.assertNotIn("không có mẫu nào khớp bộ lọc", r_amd["answer"])

            # 5. Fresh AMD + 5080 build (64GB RAM) -> "ram 32gb thoi" -> lowers RAM to 32GB while keeping CPU & GPU
            r_amd_5080 = svc.public_chat(query_text="tui muon build cho chip amd voi 5080", session_id=sid)
            ab_amd_full = svc.advisor.memory.get_state(sid).active_build
            self.assertEqual(ab_amd_full["parts"]["GPU"].gpu_series, "RTX 5080")
            self.assertEqual(ab_amd_full["parts"]["CPU"].platform, "amd")
            self.assertEqual(ab_amd_full["parts"]["RAM"].capacity_gb, 64)
            cpu_amd_id = ab_amd_full["parts"]["CPU"].doc_id
            self.assertIn("RTX 5080", r_amd_5080["answer"])

            r_ram32 = svc.public_chat(query_text="ram 32gb thoi", session_id=sid)
            ab_ram32 = svc.advisor.memory.get_state(sid).active_build
            self.assertEqual(ab_ram32["parts"]["RAM"].capacity_gb, 32)
            self.assertEqual(ab_ram32["parts"]["CPU"].doc_id, cpu_amd_id)
            self.assertEqual(ab_ram32["parts"]["GPU"].gpu_series, "RTX 5080")
            self.assertIn("hạ RAM", r_ram32["answer"])
            self.assertNotIn("Mình vẫn đang giữ cấu hình PC", r_ram32["answer"])

            # 6. Typo follow-up "chinh ra xxuong 32gb" after raising to 64GB -> still lowers RAM cleanly
            svc.public_chat(query_text="ram 64gb", session_id=sid)
            self.assertEqual(svc.advisor.memory.get_state(sid).active_build["parts"]["RAM"].capacity_gb, 64)
            r_typo = svc.public_chat(query_text="chinh ra xxuong 32gb", session_id=sid)
            ab_typo = svc.advisor.memory.get_state(sid).active_build
            self.assertEqual(ab_typo["parts"]["RAM"].capacity_gb, 32)
            self.assertEqual(ab_typo["parts"]["GPU"].gpu_series, "RTX 5080")
            self.assertNotIn("chủ đề mở rộng", r_typo["answer"])
            self.assertNotIn("RTX 5090", r_typo["answer"])

            # 7. Numberless RAM downgrade/upgrade ("giam ram xuong" -> 16GB, "nang ram len" -> 32GB)
            r_ram_down = svc.public_chat(query_text="giam ram xuong", session_id=sid)
            self.assertEqual(svc.advisor.memory.get_state(sid).active_build["parts"]["RAM"].capacity_gb, 16)
            self.assertNotIn("chủ đề mở rộng", r_ram_down["answer"])
            r_ram_up = svc.public_chat(query_text="nang ram len", session_id=sid)
            self.assertEqual(svc.advisor.memory.get_state(sid).active_build["parts"]["RAM"].capacity_gb, 32)
            self.assertNotIn("chủ đề mở rộng", r_ram_up["answer"])

            # 8. Brand-consistent reference URLs: Corsair/Seasonic PSU must never link to Ocypus/Cooler Master
            psu_part = svc.advisor.memory.get_state(sid).active_build["parts"]["PSU"]
            if psu_part.price_source:
                self.assertIn(psu_part.brand.lower(), psu_part.price_source["matched_product"].lower())
            gpu_part = svc.advisor.memory.get_state(sid).active_build["parts"]["GPU"]
            if gpu_part.price_source and "astral" in gpu_part.product_name.lower():
                self.assertIn("astral", gpu_part.price_source["matched_product"].lower())

            # 9. Replace explicitly named CPU with opposing platform ("Intel Core Ultra 9 285K thay thành bên amd đi")
            svc.public_chat(query_text="đổi sang intel đi", session_id=sid)
            self.assertEqual(svc.advisor.memory.get_state(sid).active_build["parts"]["CPU"].platform, "intel")
            r_swap_named = svc.public_chat(query_text="Intel Core Ultra 9 285K thay thành bên amd đi", session_id=sid)
            self.assertEqual(svc.advisor.memory.get_state(sid).active_build["parts"]["CPU"].platform, "amd")
            self.assertIn("AMD", r_swap_named["answer"])

            # 10. Strict OOD refusal even mid-session with an active PC build
            for ood_q in ("nay trời mấy độ", "trời nay có mưa khongo", "bạn ăn cơm chưa", "hôm nay thứ mấy"):
                r_ood = svc.public_chat(query_text=ood_q, session_id=sid)
                self.assertEqual(r_ood.get("route_state"), "BLURRY_OR_IRRELEVANT")
                self.assertEqual(r_ood.get("model_name"), "smart_ood_guard")
                self.assertNotIn("25 độ", r_ood["answer"])

            # 11. Casual Vietnamese no-display troubleshooting must hit hardware KB, never hallucinate
            r_nodisp = svc.public_chat(query_text="máy cắm nguồn k hiện màn bị j vậy", session_id=sid)
            self.assertIn("EZ Debug", r_nodisp["answer"])
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
