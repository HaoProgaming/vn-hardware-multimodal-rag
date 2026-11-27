"""WP7.1 Core Assistant Service & Real-Time Telemetry Store.

Provides thread-safe orchestration across:
- Speech-to-Text (`VietnameseHardwareSTT`)
- Adaptive Multimodal Router (`AdaptiveMultimodalRouter`)
- Visual Query Expansion + Hybrid RAG + Grounded Generation (`P` / `B0` / `B1` / `B2`)
- Live phase-latency & VRAM telemetry recording (`TelemetryStore`).
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

from src.app.stt_whisper import VietnameseHardwareSTT
from src.inference.baseline_pipelines import (
    BaselineB0Pipeline,
    BaselineB1Pipeline,
    BaselineB2Pipeline,
)
from src.inference.proposed_pipeline import ProposedSystemPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.hardware import PROJECT_ROOT, detect_hardware_profile, load_yaml


class TelemetryStore:
    """Thread-safe ring buffer & JSONL logger for live inference telemetry."""

    def __init__(
        self,
        max_history: int = 200,
        log_path: Path | str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=max_history)
        self.log_path = Path(log_path) if log_path else None

    def record(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._events.append(event)
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._events)

        n = len(items)
        if n == 0:
            return {
                "total_requests": 0,
                "route_counts": {},
                "mean_latencies_ms": {
                    "t_router_ms": 0.0,
                    "t_vqe_ms": 0.0,
                    "t_retrieval_ms": 0.0,
                    "t_gen_ms": 0.0,
                    "t_total_ms": 0.0,
                },
                "max_peak_vram_gb": 0.0,
                "recent_traces": [],
            }

        route_counts: dict[str, int] = {}
        for ev in items:
            rs = str(ev.get("route_state") or "BASELINE")
            route_counts[rs] = route_counts.get(rs, 0) + 1

        def _mean(key: str) -> float:
            vals = [float(ev.get("latency_vram", {}).get(key, 0.0)) for ev in items]
            return round(sum(vals) / float(n), 2)

        peak_max = max(
            float(ev.get("latency_vram", {}).get("peak_vram_gb", 0.0)) for ev in items
        )
        return {
            "total_requests": n,
            "route_counts": route_counts,
            "mean_latencies_ms": {
                "t_router_ms": _mean("t_router_ms"),
                "t_vqe_ms": _mean("t_vqe_ms"),
                "t_retrieval_ms": _mean("t_retrieval_ms"),
                "t_gen_ms": _mean("t_gen_ms"),
                "t_total_ms": _mean("t_total_ms"),
            },
            "max_peak_vram_gb": round(peak_max, 4),
            "recent_traces": list(reversed(items[-25:])),
        }


class MultimodalAssistantService:
    """Facade wrapping P and B0/B1/B2 systems for REST API & Web UI serving."""

    def __init__(
        self,
        mode: str = "local_verify",
        hardware_profile_name: str | None = None,
        use_hf_retriever: bool = False,
        telemetry_path: Path | str | None = "experiments/app_telemetry.jsonl",
    ) -> None:
        self.mode = mode
        self.hardware_profile = detect_hardware_profile(hardware_profile_name)
        self.use_hf_retriever = use_hf_retriever
        self._lock = threading.Lock()

        t_path = (
            (PROJECT_ROOT / telemetry_path)
            if (telemetry_path and not Path(telemetry_path).is_absolute())
            else (Path(telemetry_path) if telemetry_path else None)
        )
        self.telemetry_store = TelemetryStore(log_path=t_path)

        p_cfg = load_yaml(PROJECT_ROOT / "configs/p_proposed_system.yaml")
        self.retriever = HybridRetriever.from_config(
            pipeline_config=p_cfg,
            hardware_profile=self.hardware_profile,
            use_hf_models=use_hf_retriever,
        )
        self.stt = VietnameseHardwareSTT(
            model_name=str(
                self.hardware_profile.get("stt", {}).get("model_name", "vinai/PhoWhisper-small")
            ),
            device=str(self.hardware_profile.get("stt", {}).get("device", "cpu")),
        )
        self._pipelines: dict[str, Any] = {
            "P": ProposedSystemPipeline(
                hardware_profile=self.hardware_profile,
                retriever=self.retriever,
                mode=self.mode,
                use_hf_retriever=self.use_hf_retriever,
            )
        }

    def _get_pipeline(self, variant: str) -> Any:
        key = variant.upper()
        if key not in self._pipelines:
            if key == "B0":
                self._pipelines[key] = BaselineB0Pipeline(
                    hardware_profile=self.hardware_profile, mode=self.mode
                )
            elif key == "B1":
                self._pipelines[key] = BaselineB1Pipeline(
                    hardware_profile=self.hardware_profile,
                    retriever=self.retriever,
                    mode=self.mode,
                    use_hf_retriever=self.use_hf_retriever,
                )
            elif key == "B2":
                self._pipelines[key] = BaselineB2Pipeline(
                    hardware_profile=self.hardware_profile, mode=self.mode
                )
            else:
                key = "P"
        return self._pipelines[key]

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "hardware_profile": self.hardware_profile.get("profile_name"),
            "execution_mode": self.mode,
            "indexed_chunks": len(self.retriever.bm25_index.chunks),
            "dense_backend": self.retriever.dense_retriever.backend,
            "reranker_backend": self.retriever.reranker.backend,
            "router_checkpoint_loaded": self._pipelines["P"].router._local_bundle is not None
            or self._pipelines["P"].router._classifier is not None,
            "supported_variants": ["P", "B1", "B2", "B0"],
        }

    def telemetry(self) -> dict[str, Any]:
        return self.telemetry_store.summary()

    def chat(
        self,
        query_text: str = "",
        image_bytes: bytes | None = None,
        image_filename: str | None = None,
        audio_bytes: bytes | None = None,
        audio_filename: str | None = None,
        session_id: str | None = None,
        system_variant: str = "P",
    ) -> dict[str, Any]:
        """Handles multimodal user query (text + optional image + optional audio)."""
        tmp_files: list[str] = []
        try:
            effective_query = (query_text or "").strip()
            stt_info: dict[str, Any] | None = None

            if audio_bytes:
                suffix = Path(audio_filename or "audio.wav").suffix or ".wav"
                fd, tmp_audio = tempfile.mkstemp(suffix=suffix, prefix="chat_aud_")
                os.close(fd)
                Path(tmp_audio).write_bytes(audio_bytes)
                tmp_files.append(tmp_audio)
                stt_info = self.stt.transcribe_and_normalize(audio_path=tmp_audio)
                if not effective_query and stt_info["normalized_text"]:
                    effective_query = stt_info["normalized_text"]
            elif effective_query:
                # Apply optional hardware code-switch normalizer cleanly without harming clean text
                norm_q = self.stt.transcribe_and_normalize(transcript_override=effective_query)
                if norm_q["normalized_text"] != effective_query:
                    stt_info = norm_q
                    effective_query = norm_q["normalized_text"]

            if not effective_query:
                effective_query = "Vui lòng nhận diện linh kiện trong ảnh và cho biết thông số kỹ thuật."

            img_path: str | None = None
            if image_bytes:
                suffix = Path(image_filename or "upload.png").suffix or ".png"
                fd, tmp_img = tempfile.mkstemp(suffix=suffix, prefix="chat_img_")
                os.close(fd)
                Path(tmp_img).write_bytes(image_bytes)
                tmp_files.append(tmp_img)
                img_path = tmp_img

            variant = system_variant.upper() if system_variant else "P"
            with self._lock:
                pipe = self._get_pipeline(variant)
                result = pipe.run_query(query_text=effective_query, image_path=img_path)

            citations = [
                {
                    "rank": trace.get("final_rank", idx + 1),
                    "doc_id": trace.get("doc_id"),
                    "product_name": trace.get("product_name"),
                    "sku": trace.get("sku"),
                    "category": trace.get("category"),
                    "brand": trace.get("brand"),
                    "rerank_score": trace.get("rerank_score"),
                    "excerpt": text[:650],
                }
                for idx, (trace, text) in enumerate(
                    zip(result.get("retrieved_trace", []), result.get("retrieved_texts", []))
                )
            ]

            payload = {
                "session_id": session_id or "default",
                "system_variant": variant,
                "query_text": effective_query,
                "route_state": result.get("route_state") or "BASELINE",
                "router_confidence": result.get("router_confidence"),
                "blur_score": result.get("blur_score"),
                "vqe": result.get("vqe"),
                "enriched_query": result.get("enriched_query"),
                "answer": result["answer"],
                "citations": citations,
                "stt": stt_info,
                "latency_vram": result["latency_vram"],
                "model_name": result.get("model_name"),
                "hardware_profile": self.hardware_profile.get("profile_name"),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            self.telemetry_store.record(
                {
                    "timestamp_utc": payload["timestamp_utc"],
                    "session_id": payload["session_id"],
                    "system_variant": variant,
                    "route_state": payload["route_state"],
                    "detected_visual_sku": result.get("detected_visual_sku"),
                    "retrieved_doc_ids": result.get("retrieved_doc_ids", []),
                    "latency_vram": result["latency_vram"],
                    "query_preview": effective_query[:80],
                }
            )
            return payload
        finally:
            for p in tmp_files:
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    def close(self) -> None:
        with self._lock:
            for pipe in self._pipelines.values():
                pipe.close()
            self._pipelines.clear()
