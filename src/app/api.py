"""WP7.1 FastAPI Dual-Web Backend (Public Chatbot + Authenticated Admin Portal)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.app.auth import AdminAuthManager
from src.app.service import MultimodalAssistantService


STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_CHAT_PATH = STATIC_DIR / "index.html"
STATIC_ADMIN_PATH = STATIC_DIR / "admin.html"


def create_app(
    mode: str = "local_verify",
    hardware_profile_name: str | None = None,
    use_hf_retriever: bool = False,
) -> Any:
    """Creates async FastAPI app serving Web 1 (`/`) and protected Web 2 (`/admin`)."""
    from fastapi import FastAPI, File, Form, Request, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    app = FastAPI(
        title="VN Hardware Multimodal RAG Assistant",
        version="2.0.0",
        description="Web 1 Public Q&A Chatbot + Web 2 Authenticated Technical & Data Visualization Portal.",
    )
    service = MultimodalAssistantService(
        mode=mode,
        hardware_profile_name=hardware_profile_name,
        use_hf_retriever=use_hf_retriever,
    )
    auth = AdminAuthManager()
    app.state.service = service
    app.state.auth = auth

    def _check_admin(request: Request) -> bool:
        return auth.is_authenticated(request.headers.get("cookie"))

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return STATIC_CHAT_PATH.read_text(encoding="utf-8")

    @app.get("/admin", response_class=HTMLResponse)
    async def admin_page() -> str:
        return STATIC_ADMIN_PATH.read_text(encoding="utf-8")

    @app.get("/api/v1/health")
    async def health() -> JSONResponse:
        return JSONResponse(service.public_health())

    @app.post("/api/v1/chat")
    async def chat(
        query_text: str = Form(""),
        session_id: str = Form("default"),
        image: UploadFile | None = File(None),
        audio: UploadFile | None = File(None),
    ) -> JSONResponse:
        img_bytes = await image.read() if image is not None else None
        img_name = image.filename if image is not None else None
        aud_bytes = await audio.read() if audio is not None else None
        aud_name = audio.filename if audio is not None else None
        payload = service.public_chat(
            query_text=query_text,
            image_bytes=img_bytes,
            image_filename=img_name,
            audio_bytes=aud_bytes,
            audio_filename=aud_name,
            session_id=session_id,
        )
        return JSONResponse(payload)

    def _unauth_response() -> JSONResponse:
        return JSONResponse(
            {"error": "Phiên đăng nhập đã hết hạn hoặc bạn chưa đăng nhập.", "code": "UNAUTHORIZED"},
            status_code=401,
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
        ok, err_code, err_msg = auth.authenticate_detailed(uname, pw)
        if not ok:
            return JSONResponse({"error": err_msg, "code": err_code}, status_code=401)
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

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        service.close()

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=8080)
