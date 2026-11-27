"""WP7.1 FastAPI RESTful Backend (`POST /api/v1/chat`, `/api/v1/health`, `/api/v1/telemetry`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.app.service import MultimodalAssistantService


STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def create_app(
    mode: str = "local_verify",
    hardware_profile_name: str | None = None,
    use_hf_retriever: bool = False,
) -> Any:
    """Creates and configures the async FastAPI application."""
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI(
        title="VN Hardware Multimodal RAG Assistant",
        version="1.0.0",
        description="RESTful API & Telemetry Dashboard cho Trợ lý ảo Đa phương thức Tiếng Việt.",
    )
    service = MultimodalAssistantService(
        mode=mode,
        hardware_profile_name=hardware_profile_name,
        use_hf_retriever=use_hf_retriever,
    )
    app.state.service = service

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return STATIC_INDEX_PATH.read_text(encoding="utf-8")

    @app.get("/api/v1/health")
    async def health() -> JSONResponse:
        return JSONResponse(service.health())

    @app.get("/api/v1/telemetry")
    async def telemetry() -> JSONResponse:
        return JSONResponse(service.telemetry())

    @app.post("/api/v1/chat")
    async def chat(
        query_text: str = Form(""),
        session_id: str = Form("default"),
        system_variant: str = Form("P"),
        image: UploadFile | None = File(None),
        audio: UploadFile | None = File(None),
    ) -> JSONResponse:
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
