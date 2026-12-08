"""WP7.1 FastAPI Dual-Web Backend (Public Chatbot + Authenticated Admin Portal).

Provides 100% endpoint parity with `standalone_server.py`:
- Public Chatbot (`GET /`, `POST /api/v1/chat`, `POST /api/v1/chat/stream` SSE,
  `GET/DELETE /api/v1/sessions`, `GET /api/v1/catalog`, `GET /api/v1/health`)
- Protected Admin Portal (`GET /admin`, `POST /api/v1/admin/login`, `POST /api/v1/admin/logout`,
  `GET /api/v1/admin/session`, `GET /api/v1/admin/overview`, `GET /api/v1/telemetry`,
  `GET /api/v1/admin/figures/{filename}`, `POST /api/v1/admin/playground`).
"""

import base64
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import Any

from src.app.storage_config import apply_storage_environment

apply_storage_environment()

from src.app.auth import AdminAuthManager
from src.app.service import InvalidImageError, MultimodalAssistantService
from src.utils.reproducibility import set_global_seed


STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_CHAT_PATH = STATIC_DIR / "index.html"
STATIC_ADMIN_PATH = STATIC_DIR / "admin.html"


def create_app(
    mode: str = "local_verify",
    hardware_profile_name: str | None = None,
    use_hf_retriever: bool = False,
    preload_on_startup: bool | None = None,
) -> Any:
    """Creates async FastAPI app serving Web 1 (`/`) and protected Web 2 (`/admin`)."""
    from fastapi import FastAPI, File, Form, Request, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

    set_global_seed(42)
    service = MultimodalAssistantService(
        mode=mode,
        hardware_profile_name=hardware_profile_name,
        use_hf_retriever=use_hf_retriever,
    )
    auth = AdminAuthManager()
    should_preload = (
        preload_on_startup
        if preload_on_startup is not None
        else (os.environ.get("VN_RAG_PRELOAD_ON_STARTUP", "").strip() == "1")
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            if should_preload:
                service.warmup_all()
            yield
        finally:
            service.close()

    app = FastAPI(
        title="VN Hardware Multimodal RAG Assistant",
        version="2.1.0",
        description="Web 1 Public Q&A Chatbot (SSE Streaming + Catalog) + Web 2 Authenticated Technical Portal.",
        lifespan=_lifespan,
        # The app records its own telemetry. Disable FastAPI's optional OpenTelemetry logs.
        telemetry={"logs": False},
    )
    app.state.service = service
    app.state.auth = auth

    @app.exception_handler(InvalidImageError)
    async def _invalid_image(_request: Request, exc: InvalidImageError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=422)

    @app.middleware("http")
    async def _security_headers_middleware(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    async def _parse_chat_request(request: Request) -> tuple[str, str, str, bytes | None, str | None, bytes | None, str | None]:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            data = await request.json()
            q = str(data.get("query_text", ""))
            sid = str(data.get("session_id", "default"))
            var = str(data.get("system_variant", "P"))
            img_b = base64.b64decode(str(data["image_base64"]).split(",")[-1]) if data.get("image_base64") else None
            img_n = str(data.get("image_filename", "upload.png")) if img_b else None
            aud_b = base64.b64decode(str(data["audio_base64"]).split(",")[-1]) if data.get("audio_base64") else None
            aud_n = str(data.get("audio_filename", "audio.wav")) if aud_b else None
            return q, sid, var, img_b, img_n, aud_b, aud_n

        async with request.form() as form:
            q = str(form.get("query_text") or "")
            sid = str(form.get("session_id") or "default")
            var = str(form.get("system_variant") or "P")
            img_field = form.get("image")
            aud_field = form.get("audio")
            img_b = await img_field.read() if hasattr(img_field, "read") else None
            img_n = getattr(img_field, "filename", None) if img_b else None
            aud_b = await aud_field.read() if hasattr(aud_field, "read") else None
            aud_n = getattr(aud_field, "filename", None) if aud_b else None
        return q, sid, var, (img_b or None), img_n, (aud_b or None), aud_n

    def _check_admin(request: Request) -> bool:
        return auth.is_authenticated(request.headers.get("cookie"))

    def _unauth_response() -> JSONResponse:
        return JSONResponse(
            {"error": "Phiên đăng nhập đã hết hạn hoặc bạn chưa đăng nhập.", "code": "UNAUTHORIZED"},
            status_code=401,
        )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return STATIC_CHAT_PATH.read_text(encoding="utf-8")

    @app.get("/admin", response_class=HTMLResponse)
    async def admin_page() -> str:
        return STATIC_ADMIN_PATH.read_text(encoding="utf-8")

    @app.get("/api/v1/health")
    async def health() -> JSONResponse:
        return JSONResponse(service.public_health())

    @app.get("/api/v1/catalog")
    async def catalog_search(q: str = "", category: str = "", limit: int = 12) -> JSONResponse:
        return JSONResponse({"items": service.search_catalog(query=q, category=(category or None), limit=limit)})

    @app.get("/api/v1/catalog/{item_id}")
    async def catalog_item(item_id: str) -> JSONResponse:
        item = service.get_catalog_item(item_id)
        if item is None:
            return JSONResponse({"error": "Product not found"}, status_code=404)
        return JSONResponse({"item": item})

    @app.get("/api/v1/sessions")
    async def list_sessions() -> JSONResponse:
        return JSONResponse({"sessions": service.list_public_sessions()})

    @app.delete("/api/v1/sessions")
    async def clear_sessions() -> JSONResponse:
        return JSONResponse({"cleared": service.clear_all_public_sessions()})

    @app.get("/api/v1/sessions/{session_id}")
    async def get_session(session_id: str) -> JSONResponse:
        sess = service.get_public_session(session_id)
        if sess is None:
            return JSONResponse({"error": "Session not found"}, status_code=404)
        return JSONResponse({"session": sess})

    @app.delete("/api/v1/sessions/{session_id}")
    async def delete_session(session_id: str) -> JSONResponse:
        deleted = service.delete_public_session(session_id)
        return JSONResponse({"deleted": deleted, "session_id": session_id})

    @app.post("/api/v1/chat")
    async def chat(request: Request) -> JSONResponse:
        q, sid, _var, img_b, img_n, aud_b, aud_n = await _parse_chat_request(request)
        payload = service.public_chat(
            query_text=q,
            image_bytes=img_b,
            image_filename=img_n,
            audio_bytes=aud_b,
            audio_filename=aud_n,
            session_id=sid,
        )
        return JSONResponse(payload)

    @app.post("/api/v1/chat/stream")
    async def chat_stream(request: Request) -> StreamingResponse:
        q, sid, _var, img_b, img_n, aud_b, aud_n = await _parse_chat_request(request)

        def _event_gen() -> Any:
            try:
                for ev_name, ev_data in service.stream_public_chat(
                    query_text=q,
                    image_bytes=img_b,
                    image_filename=img_n,
                    audio_bytes=aud_b,
                    audio_filename=aud_n,
                    session_id=sid,
                ):
                    yield f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/admin/session")
    async def admin_session(request: Request) -> JSONResponse:
        user = auth.get_authenticated_user(request.headers.get("cookie"))
        return JSONResponse({"authenticated": user is not None, "username": user})

    @app.post("/api/v1/admin/login")
    async def admin_login(request: Request) -> JSONResponse:
        data = await request.json()
        uname = str(data.get("username", ""))
        pw = str(data.get("password", ""))
        client_ip = str(request.client.host) if request.client else "global"
        ok, err_code, err_msg = auth.authenticate_detailed(uname, pw, client_id=client_ip)
        if not ok:
            status_code = 429 if err_code == "TOO_MANY_ATTEMPTS" else 401
            return JSONResponse({"error": err_msg, "code": err_code}, status_code=status_code)
        token = auth.create_session_token(auth.username)
        resp = JSONResponse({"authenticated": True, "username": auth.username})
        resp.headers["Set-Cookie"] = auth.build_set_cookie_header(token)
        return resp

    @app.post("/api/v1/admin/logout")
    async def admin_logout(request: Request) -> JSONResponse:
        auth.revoke_cookie(request.headers.get("cookie"))
        resp = JSONResponse({"authenticated": False})
        resp.headers["Set-Cookie"] = auth.build_clear_cookie_header()
        return resp

    @app.get("/api/v1/admin/overview")
    async def admin_overview(request: Request) -> JSONResponse:
        if not _check_admin(request):
            return _unauth_response()
        return JSONResponse(service.admin_overview())

    @app.get("/api/v1/telemetry")
    async def telemetry(request: Request) -> JSONResponse:
        if not _check_admin(request):
            return _unauth_response()
        return JSONResponse(service.telemetry())

    @app.get("/api/v1/admin/figures/{filename}")
    async def admin_figure(filename: str, request: Request) -> Any:
        if not _check_admin(request):
            return _unauth_response()
        fig_path = service.resolve_figure_path(filename)
        if fig_path is None or not fig_path.is_file():
            return JSONResponse({"error": "Figure not found"}, status_code=404)
        return FileResponse(fig_path, media_type="image/png")

    @app.post("/api/v1/admin/playground")
    async def admin_playground(
        request: Request,
        query_text: str = Form(""),
        session_id: str = Form("admin-playground"),
        system_variant: str = Form("P"),
        image: UploadFile | None = File(None),
        audio: UploadFile | None = File(None),
    ) -> JSONResponse:
        if not _check_admin(request):
            return _unauth_response()
        img_bytes = await image.read() if image is not None else None
        img_name = image.filename if image is not None else None
        aud_bytes = await audio.read() if audio is not None else None
        aud_name = audio.filename if audio is not None else None
        payload = service.chat(
            query_text=query_text,
            image_bytes=img_bytes,
            image_filename=img_name,
            audio_bytes=aud_bytes,
            audio_filename=aud_name,
            session_id=session_id,
            system_variant=system_variant,
        )
        return JSONResponse(payload)

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=8080)
