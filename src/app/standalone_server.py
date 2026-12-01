"""Standalone Dual-Web HTTP Server (Public Q&A Chatbot + Authenticated Admin Portal).

Serves:
- Web 1 (`GET /`): Minimal Public Q&A Chatbot (`POST /api/v1/chat`, `GET /api/v1/health`).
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
from email.parser import BytesParser
from email.policy import default as email_policy
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
from typing import Any
import urllib.parse

from src.app.auth import AdminAuthManager
from src.app.service import MultimodalAssistantService


STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_CHAT_PATH = STATIC_DIR / "index.html"
STATIC_ADMIN_PATH = STATIC_DIR / "admin.html"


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
        data = json.loads((body.decode("utf-8") or "{}"))
        query_text = str(data.get("query_text", ""))
        session_id = str(data.get("session_id", "default"))
        system_variant = str(data.get("system_variant", "P"))
        if data.get("image_base64"):
            b64 = str(data["image_base64"]).split(",")[-1]
            img_bytes = base64.b64decode(b64)
            img_name = str(data.get("image_filename", "upload.png"))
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
        def _send_json(
            self,
            payload: dict[str, Any],
            code: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, content: bytes, content_type: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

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
            path = self.path.split("?", 1)[0]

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
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            ctype = self.headers.get("Content-Type", "application/json")

            if path == "/api/v1/chat":
                if portal == "admin":
                    self._send_json({"error": "Public chat disabled on admin-only server"}, code=404)
                    return
                query_text, session_id, _var, img_b, img_n, aud_b, aud_n = _extract_chat_inputs(
                    ctype, body
                )
                payload = service.public_chat(
                    query_text=query_text,
                    image_bytes=img_b,
                    image_filename=img_n,
                    audio_bytes=aud_b,
                    audio_filename=aud_n,
                    session_id=session_id,
                )
                self._send_json(payload)
                return

            if path == "/api/v1/admin/login":
                if portal == "chat":
                    self._send_json({"error": "Not found"}, code=404)
                    return
                try:
                    data = json.loads(body.decode("utf-8") or "{}")
                except json.JSONDecodeError:
                    self._send_json({"error": "Invalid JSON"}, code=400)
                    return
                uname = str(data.get("username", ""))
                pw = str(data.get("password", ""))
                ok, err_code, err_msg = auth.authenticate_detailed(uname, pw)
                if not ok:
                    self._send_json({"error": err_msg, "code": err_code}, code=401)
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
                query_text, session_id, system_variant, img_b, img_n, aud_b, aud_n = _extract_chat_inputs(
                    ctype, body
                )
                payload = service.chat(
                    query_text=query_text,
                    image_bytes=img_b,
                    image_filename=img_n,
                    audio_bytes=aud_b,
                    audio_filename=aud_n,
                    session_id=session_id,
                    system_variant=system_variant,
                )
                self._send_json(payload)
                return

            self._send_json({"error": "Not found"}, code=404)

        def do_DELETE(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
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
    args = parser.parse_args()

    bind_host = "0.0.0.0" if args.lan else args.host
    server, service, auth = create_standalone_server(
        host=bind_host, port=args.port, mode=args.mode, portal=args.portal
    )
    if args.mode == "live_engine":
        gc.collect()
        try:
            pipe_p = service._pipelines["P"]
            pipe_p._get_engine(pipe_p.fast_text_role).load()
            print("[LiveEngine] Pre-loaded fast_text model on startup.")
        except Exception as exc:
            print(f"[LiveEngine] Startup pre-load skipped ({exc!r}); will load on demand.")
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
