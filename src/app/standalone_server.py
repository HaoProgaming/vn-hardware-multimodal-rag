"""Standalone HTTP Server Fallback for Environments Without `fastapi`/`uvicorn`.

Exposes the exact same API contract (`/`, `/api/v1/health`, `/api/v1/telemetry`,
`/api/v1/chat` JSON/base64 & multipart/form-data) using Python standard library
`ThreadingHTTPServer` so the demo prototype runs immediately on the RTX 3050 laptop.
"""

from __future__ import annotations

import argparse
import base64
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from src.app.service import MultimodalAssistantService


STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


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


def create_standalone_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    mode: str = "local_verify",
    hardware_profile_name: str | None = None,
) -> tuple[ThreadingHTTPServer, MultimodalAssistantService]:
    """Builds a ready-to-serve ThreadingHTTPServer bound to `(host, port)`."""
    service = MultimodalAssistantService(
        mode=mode,
        hardware_profile_name=hardware_profile_name,
    )

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path == "/index.html":
                html = STATIC_INDEX_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/api/v1/health":
                self._send_json(service.health())
            elif self.path == "/api/v1/telemetry":
                self._send_json(service.telemetry())
            else:
                self._send_json({"error": "Not found"}, code=404)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/v1/chat":
                self._send_json({"error": "Not found"}, code=404)
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            ctype = self.headers.get("Content-Type", "application/json")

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
                data = json.loads(body.decode("utf-8") or "{}")
                query_text = str(data.get("query_text", ""))
                session_id = str(data.get("session_id", "default"))
                system_variant = str(data.get("system_variant", "P"))
                if data.get("image_base64"):
                    b64 = str(data["image_base64"]).split(",")[-1]
                    img_bytes = base64.b64decode(b64)
                    img_name = str(data.get("image_filename", "upload.png"))

            payload = service.chat(
                query_text=query_text,
                image_bytes=img_bytes,
                image_filename=img_name,
                audio_bytes=aud_bytes,
                audio_filename=aud_name,
                session_id=session_id,
                system_variant=system_variant,
            )
            self._send_json(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, service


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Web Chatbot & Telemetry Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mode", choices=("local_verify", "live_engine"), default="local_verify")
    args = parser.parse_args()

    server, service = create_standalone_server(host=args.host, port=args.port, mode=args.mode)
    print(f"[Server] Serving VN Hardware Multimodal RAG Prototype on http://{args.host}:{args.port}")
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
