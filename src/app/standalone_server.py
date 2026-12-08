"""Standalone Dual-Web HTTP Server (Public Q&A Chatbot + Authenticated Admin Portal).

Serves:
- Web 1 (`GET /`): Public Q&A Chatbot (`POST /api/v1/chat`, `POST /api/v1/chat/stream`,
  `GET/DELETE /api/v1/sessions`, `GET /api/v1/catalog`, `GET /api/v1/health`).
- Web 2 (`GET /admin`): Authenticated Technical Telemetry & Data Visualization Portal
  (`POST /api/v1/admin/login`, `POST /api/v1/admin/logout`, `GET /api/v1/admin/session`,
   `GET /api/v1/admin/overview`, `GET /api/v1/telemetry`, `GET /api/v1/admin/figures/<fn>`,
   `POST /api/v1/admin/playground`).

Supports `--portal all|chat|admin` so both web apps can run on a single port (`/` and `/admin`)
or on two dedicated ports (`--portal chat --port 8080` and `--portal admin --port 8081`).
"""

from __future__ import annotations

import argparse
import base64
import binascii
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
from typing import Any
import urllib.parse

from src.app.storage_config import apply_storage_environment

apply_storage_environment()

from src.app.auth import AdminAuthManager
from src.app.service import InvalidImageError, MultimodalAssistantService
from src.utils.reproducibility import set_global_seed


STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_CHAT_PATH = STATIC_DIR / "index.html"
STATIC_ADMIN_PATH = STATIC_DIR / "admin.html"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB payload safety cap

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "SAMEORIGIN"),
    ("Referrer-Policy", "strict-origin-when-cross-origin"),
)


def _parse_multipart(content_type: str, body: bytes) -> dict[str, tuple[bytes, str | None]]:
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_policy).parsebytes(raw)
    fields: dict[str, tuple[bytes, str | None]] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            fields[str(name)] = (payload, filename)
    return fields


def _extract_chat_inputs(
    ctype: str, body: bytes
) -> tuple[str, str, str, bytes | None, str | None, bytes | None, str | None]:
    query_text = ""
    session_id = "default"
    system_variant = "P"
    img_bytes: bytes | None = None
    img_name: str | None = None
    aud_bytes: bytes | None = None
    aud_name: str | None = None

    if "multipart/form-data" in ctype:
        fields = _parse_multipart(ctype, body)
        if "query_text" in fields:
            query_text = fields["query_text"][0].decode("utf-8", errors="replace")
        if "session_id" in fields:
            session_id = fields["session_id"][0].decode("utf-8", errors="replace")
        if "system_variant" in fields:
            system_variant = fields["system_variant"][0].decode("utf-8", errors="replace")
        if "image" in fields and fields["image"][0]:
            img_bytes, img_name = fields["image"]
        if "audio" in fields and fields["audio"][0]:
            aud_bytes, aud_name = fields["audio"]
    else:
        try:
            data = json.loads((body.decode("utf-8") or "{}"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid JSON request body") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        query_text = str(data.get("query_text", ""))
        session_id = str(data.get("session_id", "default"))
        system_variant = str(data.get("system_variant", "P"))
        if data.get("image_base64"):
            b64 = str(data["image_base64"]).split(",")[-1]
            try:
                img_bytes = base64.b64decode(b64, validate=False)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("Invalid base64 image payload") from exc
            img_name = str(data.get("image_filename", "upload.png"))
        if data.get("audio_base64"):
            b64_a = str(data["audio_base64"]).split(",")[-1]
            try:
                aud_bytes = base64.b64decode(b64_a, validate=False)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("Invalid base64 audio payload") from exc
            aud_name = str(data.get("audio_filename", "audio.wav"))
    return query_text, session_id, system_variant, img_bytes, img_name, aud_bytes, aud_name


def create_standalone_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    mode: str = "local_verify",
    hardware_profile_name: str | None = None,
    portal: str = "all",
    admin_username: str | None = None,
    admin_password: str | None = None,
) -> tuple[ThreadingHTTPServer, MultimodalAssistantService, AdminAuthManager]:
    """Builds ThreadingHTTPServer hosting Web 1 (Chatbot) and Web 2 (Admin Portal)."""
    service = MultimodalAssistantService(
        mode=mode,
        hardware_profile_name=hardware_profile_name,
    )
    auth = AdminAuthManager(username=admin_username, password=admin_password)

    class _Handler(BaseHTTPRequestHandler):
        def _write_security_headers(self, is_api: bool = True) -> None:
            for hk, hv in _SECURITY_HEADERS:
                self.send_header(hk, hv)
            if is_api:
                self.send_header("Cache-Control", "no-store")

        def _send_json(
            self,
            payload: dict[str, Any],
            code: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self._write_security_headers(is_api=True)
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def _send_bytes(self, content: bytes, content_type: str, code: int = 200) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self._write_security_headers(is_api=False)
                self.end_headers()
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def _require_admin(self) -> bool:
            if portal == "chat":
                self._send_json({"error": "Not found"}, code=404)
                return False
            if not auth.is_authenticated(self.headers.get("Cookie")):
                self._send_json(
                    {"error": "Phiên đăng nhập đã hết hạn hoặc bạn chưa đăng nhập.", "code": "UNAUTHORIZED"},
                    code=401,
                )
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                if portal == "admin":
                    self._send_bytes(STATIC_ADMIN_PATH.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._send_bytes(STATIC_CHAT_PATH.read_bytes(), "text/html; charset=utf-8")
                return

            if path in ("/admin", "/admin/"):
                if portal == "chat":
                    self._send_json({"error": "Admin portal disabled on chat-only server"}, code=404)
                    return
                self._send_bytes(STATIC_ADMIN_PATH.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/v1/health":
                self._send_json(service.public_health())
                return

            if path == "/api/v1/catalog":
                q = str((qs.get("q") or [""])[0])
                cat = str((qs.get("category") or [""])[0]) or None
                try:
                    limit = int((qs.get("limit") or ["12"])[0])
                except ValueError:
                    limit = 12
                self._send_json({"items": service.search_catalog(query=q, category=cat, limit=limit)})
                return

            if path.startswith("/api/v1/catalog/"):
                ident = urllib.parse.unquote(path[len("/api/v1/catalog/") :]).strip("/")
                item = service.get_catalog_item(ident) if ident else None
                if item is None:
                    self._send_json({"error": "Product not found"}, code=404)
                    return
                self._send_json({"item": item})
                return

            if path == "/api/v1/sessions":
                if portal == "admin":
                    self._send_json({"error": "Not found"}, code=404)
                    return
                self._send_json({"sessions": service.list_public_sessions()})
                return

            if path.startswith("/api/v1/sessions/"):
                if portal == "admin":
                    self._send_json({"error": "Not found"}, code=404)
                    return
                sid = urllib.parse.unquote(path[len("/api/v1/sessions/") :]).strip("/")
                sess = service.get_public_session(sid) if sid else None
                if sess is None:
                    self._send_json({"error": "Session not found"}, code=404)
                    return
                self._send_json({"session": sess})
                return

            if path == "/api/v1/admin/session":
                if portal == "chat":
                    self._send_json({"error": "Not found"}, code=404)
                    return
                user = auth.get_authenticated_user(self.headers.get("Cookie"))
                self._send_json({"authenticated": user is not None, "username": user})
                return

            if path == "/api/v1/admin/overview":
                if not self._require_admin():
                    return
                self._send_json(service.admin_overview())
                return

            if path == "/api/v1/telemetry":
                if not self._require_admin():
                    return
                self._send_json(service.telemetry())
                return

            if path.startswith("/api/v1/admin/figures/"):
                if not self._require_admin():
                    return
                fname = path[len("/api/v1/admin/figures/") :]
                fig_path = service.resolve_figure_path(fname)
                if fig_path is None or not fig_path.is_file():
                    self._send_json({"error": "Figure not found"}, code=404)
                    return
                self._send_bytes(fig_path.read_bytes(), "image/png")
                return

            self._send_json({"error": "Not found"}, code=404)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"error": "Invalid Content-Length"}, code=400)
                return
            if length < 0 or length > MAX_UPLOAD_BYTES:
                self._send_json(
                    {"error": "Tệp tải lên vượt quá giới hạn an toàn (tối đa 15 MB).", "code": "PAYLOAD_TOO_LARGE"},
                    code=413,
                )
                return
            body = self.rfile.read(length) if length > 0 else b""
            ctype = self.headers.get("Content-Type", "application/json")

            if path == "/api/v1/chat":
                if portal == "admin":
                    self._send_json({"error": "Public chat disabled on admin-only server"}, code=404)
                    return
                try:
                    query_text, session_id, _var, img_b, img_n, aud_b, aud_n = _extract_chat_inputs(ctype, body)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, code=400)
                    return
                try:
                    payload = service.public_chat(
                        query_text=query_text,
                        image_bytes=img_b,
                        image_filename=img_n,
                        audio_bytes=aud_b,
                        audio_filename=aud_n,
                        session_id=session_id,
                    )
                    self._send_json(payload)
                except InvalidImageError as exc:
                    self._send_json({"error": str(exc)}, code=422)
                except Exception as exc:
                    self._send_json({"error": f"Lỗi xử lý truy vấn: {exc}"}, code=500)
                return

            if path == "/api/v1/chat/stream":
                if portal == "admin":
                    self._send_json({"error": "Public chat disabled on admin-only server"}, code=404)
                    return
                try:
                    query_text, session_id, _var, img_b, img_n, aud_b, aud_n = _extract_chat_inputs(ctype, body)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, code=400)
                    return
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache, no-store")
                    self.send_header("Connection", "close")
                    self.send_header("X-Accel-Buffering", "no")
                    self._write_security_headers(is_api=False)
                    self.end_headers()
                    for ev_name, ev_data in service.stream_public_chat(
                        query_text=query_text,
                        image_bytes=img_b,
                        image_filename=img_n,
                        audio_bytes=aud_b,
                        audio_filename=aud_n,
                        session_id=session_id,
                    ):
                        chunk_bytes = (
                            f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(chunk_bytes)
                        self.wfile.flush()
                    self.close_connection = True
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True
                except Exception as exc:
                    try:
                        err_bytes = (
                            f"event: error\ndata: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(err_bytes)
                        self.wfile.flush()
                    except OSError:
                        pass
                    self.close_connection = True
                return

            if path == "/api/v1/admin/login":
                if portal == "chat":
                    self._send_json({"error": "Not found"}, code=404)
                    return
                try:
                    data = json.loads(body.decode("utf-8") or "{}")
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json({"error": "Invalid JSON"}, code=400)
                    return
                uname = str(data.get("username", ""))
                pw = str(data.get("password", ""))
                client_ip = str(self.client_address[0]) if self.client_address else "global"
                ok, err_code, err_msg = auth.authenticate_detailed(uname, pw, client_id=client_ip)
                if not ok:
                    status_code = 429 if err_code == "TOO_MANY_ATTEMPTS" else 401
                    self._send_json({"error": err_msg, "code": err_code}, code=status_code)
                    return
                token = auth.create_session_token(auth.username)
                self._send_json(
                    {"authenticated": True, "username": auth.username},
                    code=200,
                    extra_headers={"Set-Cookie": auth.build_set_cookie_header(token)},
                )
                return

            if path == "/api/v1/admin/logout":
                auth.revoke_cookie(self.headers.get("Cookie"))
                self._send_json(
                    {"authenticated": False},
                    code=200,
                    extra_headers={"Set-Cookie": auth.build_clear_cookie_header()},
                )
                return

            if path == "/api/v1/admin/playground":
                if not self._require_admin():
                    return
                try:
                    query_text, session_id, system_variant, img_b, img_n, aud_b, aud_n = _extract_chat_inputs(
                        ctype, body
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, code=400)
                    return
                try:
                    payload = service.chat(
                        query_text=query_text,
                        image_bytes=img_b,
                        image_filename=img_n,
                        audio_bytes=aud_b,
                        audio_filename=aud_n,
                        session_id=session_id,
                        system_variant=system_variant,
                    )
                except InvalidImageError as exc:
                    self._send_json({"error": str(exc)}, code=422)
                    return
                self._send_json(payload)
                return

            self._send_json({"error": "Not found"}, code=404)

        def do_DELETE(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/api/v1/sessions":
                if portal == "admin":
                    self._send_json({"error": "Not found"}, code=404)
                    return
                cleared = service.clear_all_public_sessions()
                self._send_json({"cleared": cleared})
                return
            if path.startswith("/api/v1/sessions/"):
                if portal == "admin":
                    self._send_json({"error": "Not found"}, code=404)
                    return
                sid = urllib.parse.unquote(path[len("/api/v1/sessions/") :]).strip("/")
                deleted = service.delete_public_session(sid) if sid else False
                self._send_json({"deleted": deleted, "session_id": sid})
                return
            self._send_json({"error": "Not found"}, code=404)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, service, auth


def detect_lan_ipv4_addresses() -> list[str]:
    """Detects reachable non-loopback LAN IPv4 addresses for phone/laptop Wi-Fi access."""
    found: list[str] = []
    # 1) Primary default-route interface IP via UDP connect probe (no packets sent)
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))
            primary_ip = str(sock.getsockname()[0])
            if primary_ip and not primary_ip.startswith("127."):
                found.append(primary_ip)
        finally:
            sock.close()
    except OSError:
        pass
    # 2) Hostname addresses filtered to local LAN ranges
    try:
        _, _, ip_list = socket.gethostbyname_ex(socket.gethostname())
        for ip in ip_list:
            if (
                ip
                and not ip.startswith(("127.", "169.254."))
                and ip not in found
                and ":" not in ip
            ):
                found.append(ip)
    except OSError:
        pass
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dual-Web Server: Public Q&A Chatbot (/) + Authenticated Admin Portal (/admin)"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--lan",
        action="store_true",
        help="Bind to 0.0.0.0 so phones and other laptops on the same Wi-Fi/LAN can connect.",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mode", choices=("local_verify", "live_engine"), default="local_verify")
    parser.add_argument("--portal", choices=("all", "chat", "admin"), default="all")
    parser.add_argument(
        "--preload",
        dest="preload",
        action="store_true",
        default=True,
        help="Preload & warm up RAG, VnCoreNLP, Router, PhoWhisper STT, and GPU LLM at startup (default: ON).",
    )
    parser.add_argument(
        "--no-preload",
        dest="preload",
        action="store_false",
        help="Skip eager resource warmup at startup.",
    )
    parser.add_argument(
        "--warmup-role",
        choices=("text_llm", "grounded_vlm"),
        default="text_llm",
        help="Which 4-bit model role to keep resident in VRAM on startup when sequential_offload=True.",
    )
    args = parser.parse_args()

    set_global_seed(42)
    bind_host = "0.0.0.0" if args.lan else args.host
    server, service, auth = create_standalone_server(
        host=bind_host, port=args.port, mode=args.mode, portal=args.portal
    )
    if args.preload:
        print("=" * 68)
        print("[Startup Preload] Đang nạp sẵn toàn bộ tài nguyên từ ổ E: vào RAM/VRAM...")
        report = service.warmup_all(
            preload_gpu_llm=(args.mode == "live_engine"),
            gpu_role=args.warmup_role,
            verbose=True,
        )
        statuses = ", ".join(f"{stage}={data['status']}" for stage, data in report['stages'].items())
        print(f"[Startup Preload] {report['total_ms']} ms ({statuses})")
    lan_ips = detect_lan_ipv4_addresses() if bind_host == "0.0.0.0" else []
    display_hosts = ["127.0.0.1"] + lan_ips if bind_host == "0.0.0.0" else [bind_host]

    print("=" * 68)
    print(f"Hardware Multimodal RAG Server running (bind={bind_host}:{args.port}, mode={args.mode})")
    for h in display_hosts:
        tag = "Local PC" if h in ("127.0.0.1", "localhost") else "Phone / LAN"
        if args.portal in ("all", "chat"):
            print(f"  [{tag:11s}] Web 1 (Chatbot) -> http://{h}:{args.port}/")
        if args.portal in ("all", "admin"):
            adm_url = f"http://{h}:{args.port}/" if args.portal == "admin" else f"http://{h}:{args.port}/admin"
            print(f"  [{tag:11s}] Web 2 (Admin)   -> {adm_url} (user={auth.username})")
    if bind_host == "0.0.0.0":
        print(
            f"  [Firewall   ] If phone cannot connect, run PowerShell as Administrator:\n"
            f"                New-NetFirewallRule -DisplayName \"HardwareRAG-Web-{args.port}\" "
            f"-Direction Inbound -Protocol TCP -LocalPort {args.port} -Action Allow"
        )
    print("=" * 68)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
