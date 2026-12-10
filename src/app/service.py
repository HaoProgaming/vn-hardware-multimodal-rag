"""WP7.1 Core Assistant Service & Real-Time Telemetry Store.

Provides thread-safe orchestration across:
- Speech-to-Text (`VietnameseHardwareSTT`)
- Adaptive Multimodal Router (`AdaptiveMultimodalRouter`)
- Visual Query Expansion + Hybrid RAG + Grounded Generation (`P` / `B0` / `B1` / `B2`)
- Live phase-latency & VRAM telemetry recording (`TelemetryStore`).
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from typing import Any
from zipfile import BadZipFile

from PIL import Image, ImageOps

from src.app.storage_config import (
    apply_storage_environment,
    ensure_vncorenlp_on_e_drive,
    get_active_storage_config,
    get_available_commit_mb,
    get_process_memory_mb,
    reclaim_memory,
)

# Pin HF_HOME, TORCH_HOME, PIP_CACHE_DIR, and TMP/TEMP onto Drive E: before heavy imports
_BOOT_STORAGE_CFG = apply_storage_environment()

from src.app.smart_advisor import SmartHardwareAdvisor
from src.app import gpu_image_search
from src.app.stt_whisper import VietnameseHardwareSTT
from src.inference.baseline_pipelines import (
    BaselineB0Pipeline,
    BaselineB1Pipeline,
    BaselineB2Pipeline,
)
from src.inference.proposed_pipeline import ProposedSystemPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.router.visobert_router import AdaptiveMultimodalRouter
from src.utils.hardware import PROJECT_ROOT, detect_hardware_profile, load_yaml
from src.utils.reproducibility import compute_sha256, verify_frozen_test_set

logger = logging.getLogger(__name__)


class InvalidImageError(ValueError):
    """An uploaded image could not be decoded or exceeds the supported size."""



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
                "context_source_counts": {},
                "mean_latencies_ms": {
                    "t_router_ms": 0.0,
                    "t_vqe_ms": 0.0,
                    "t_retrieval_ms": 0.0,
                    "t_gen_ms": 0.0,
                    "t_total_ms": 0.0,
                },
                "p50_total_ms": 0.0,
                "p95_total_ms": 0.0,
                "max_peak_vram_gb": 0.0,
                "recent_traces": [],
            }

        route_counts: dict[str, int] = {}
        source_counts: dict[str, int] = {}
        for ev in items:
            rs = str(ev.get("route_state") or "BASELINE")
            route_counts[rs] = route_counts.get(rs, 0) + 1
            cs = str(ev.get("context_source") or "hybrid_rag")
            source_counts[cs] = source_counts.get(cs, 0) + 1

        def _mean(key: str) -> float:
            vals = [float(ev.get("latency_vram", {}).get(key, 0.0)) for ev in items]
            return round(sum(vals) / float(n), 2)

        totals_sorted = sorted(float(ev.get("latency_vram", {}).get("t_total_ms", 0.0)) for ev in items)
        p50_idx = min(n - 1, int(0.50 * (n - 1)))
        p95_idx = min(n - 1, int(0.95 * (n - 1)))
        peak_max = max(
            float(ev.get("latency_vram", {}).get("peak_vram_gb", 0.0)) for ev in items
        )
        return {
            "total_requests": n,
            "route_counts": route_counts,
            "context_source_counts": source_counts,
            "mean_latencies_ms": {
                "t_router_ms": _mean("t_router_ms"),
                "t_vqe_ms": _mean("t_vqe_ms"),
                "t_retrieval_ms": _mean("t_retrieval_ms"),
                "t_gen_ms": _mean("t_gen_ms"),
                "t_total_ms": _mean("t_total_ms"),
            },
            "p50_total_ms": round(totals_sorted[p50_idx], 2),
            "p95_total_ms": round(totals_sorted[p95_idx], 2),
            "max_peak_vram_gb": round(peak_max, 4),
            "recent_traces": list(reversed(items[-25:])),
        }


class _NoMmapSafeSlice:
    """Safetensors slice reader using buffered file reads instead of Windows mmap."""

    def __init__(self, path: str, data_offset: int, meta: dict[str, Any], fh: Any = None) -> None:
        self._path = path
        self._data_offset = data_offset
        self._meta = meta
        self._fh = fh

    def get_shape(self) -> list[int]:
        return list(self._meta["shape"])

    def get_dtype(self) -> str:
        return str(self._meta["dtype"])

    def __getitem__(self, key: Any) -> Any:
        import torch

        dtype_map = {
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "F64": torch.float64,
            "I8": torch.int8,
            "I16": torch.int16,
            "I32": torch.int32,
            "I64": torch.int64,
            "U8": torch.uint8,
            "BOOL": torch.bool,
        }
        dtype = dtype_map[str(self._meta["dtype"])]
        shape = list(self._meta["shape"])
        start, end = self._meta["data_offsets"]
        if end == start:
            tensor = torch.empty(shape, dtype=dtype)
        else:
            n_bytes = int(end) - int(start)
            buf = bytearray(n_bytes)
            if self._fh is not None and not self._fh.closed:
                self._fh.seek(self._data_offset + int(start))
                self._fh.readinto(buf)
            else:
                with open(self._path, "rb") as fh:
                    fh.seek(self._data_offset + int(start))
                    fh.readinto(buf)
            tensor = torch.frombuffer(buf, dtype=dtype).reshape(shape)
        if key is Ellipsis:
            return tensor
        sliced = tensor[key].clone()
        del tensor, buf
        return sliced


class _NoMmapSafeOpen:
    """Drop-in safe_open replacement avoiding Windows UntypedStorage.from_file access violations."""

    def __init__(self, path: Path | str, framework: str = "pt", device: str = "cpu") -> None:
        self._path = str(path)
        self.framework = framework
        self.device = device
        self._fh: Any = None
        self._reads: int = 0
        with open(self._path, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        self._data_offset = 8 + hdr_len
        self._metadata = hdr.get("__metadata__", {})
        self._tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def get_slice(self, key: str) -> _NoMmapSafeSlice:
        self._reads += 1
        if self._reads % 48 == 0:
            import gc

            gc.collect()
        return _NoMmapSafeSlice(self._path, self._data_offset, self._tensors[key], fh=self._fh)

    def get_tensor(self, key: str) -> Any:
        return self.get_slice(key)[...]

    def __enter__(self) -> _NoMmapSafeOpen:
        self._fh = open(self._path, "rb")
        return self

    def __exit__(self, *args: Any) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
        return None


def _configure_windows_live_engine_safety(hardware_profile: dict[str, Any]) -> None:
    """Prevent Windows pagefile/WDDM virtual-memory & mmap collisions during 4-bit loading."""
    if sys.platform != "win32":
        return

    if not os.environ.get("HF_HOME") and Path(r"E:\hf_cache").is_dir():
        os.environ["HF_HOME"] = r"E:\hf_cache"
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

    alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" in alloc_conf:
        cleaned = ",".join(
            part.strip()
            for part in alloc_conf.split(",")
            if part.strip() and "expandable_segments" not in part
        )
        if cleaned:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = cleaned
        else:
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    if hardware_profile.get("environment") == "local_edge":
        try:
            import transformers.modeling_utils as _tf_mu

            _tf_mu.caching_allocator_warmup = lambda *args, **kwargs: None
            _tf_mu.safe_open = _NoMmapSafeOpen
        except ImportError:
            pass


def _is_resource_exhaustion_error(exc: BaseException) -> bool:
    """Return True for CUDA OOM, Windows paging file (1455), or host memory errors."""
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "paging file is too small" in msg
        or getattr(exc, "winerror", None) == 1455
    )


MAX_INGRESS_IMAGE_DIM = 1920
_SHARED_RETRIEVER_LOCK = threading.Lock()
_SHARED_RETRIEVERS: dict[tuple[str, str, str, bool], HybridRetriever] = {}
_SHARED_ROUTER_LOCK = threading.Lock()
_SHARED_ROUTERS: dict[tuple[str, str, float, float], AdaptiveMultimodalRouter] = {}


def _get_shared_retriever(
    pipeline_config: dict[str, Any],
    hardware_profile: dict[str, Any],
    qdrant_dir: Path,
    chunks_path: Path,
    use_hf_models: bool,
) -> HybridRetriever:
    """Returns a process-shared read-only HybridRetriever and deduplicates identical chunk lists."""
    key = (
        str(hardware_profile.get("profile_name") or "default"),
        str(qdrant_dir.resolve()),
        str(chunks_path.resolve()),
        bool(use_hf_models),
    )
    with _SHARED_RETRIEVER_LOCK:
        cached = _SHARED_RETRIEVERS.get(key)
        if cached is not None:
            return cached
        ret = HybridRetriever.from_config(
            pipeline_config=pipeline_config,
            hardware_profile=hardware_profile,
            qdrant_dir=qdrant_dir,
            chunks_path=chunks_path,
            use_hf_models=use_hf_models,
        )
        bm25_chunks = getattr(ret.bm25_index, "chunks", None)
        dense_chunks = getattr(ret.dense_retriever, "chunks", None)
        if (
            isinstance(bm25_chunks, list)
            and isinstance(dense_chunks, list)
            and len(bm25_chunks) == len(dense_chunks)
            and all(a.get("chunk_id") == b.get("chunk_id") for a, b in zip(bm25_chunks, dense_chunks))
        ):
            ret.dense_retriever.chunks = bm25_chunks
        _SHARED_RETRIEVERS[key] = ret
        return ret


def _get_shared_router(
    hardware_profile: dict[str, Any],
    pipeline_config: dict[str, Any],
    checkpoint_dir: Path | None,
) -> AdaptiveMultimodalRouter:
    """Returns a process-shared read-only AdaptiveMultimodalRouter checkpoint."""
    hw_router_cfg = hardware_profile.get("router", {})
    router_cfg = pipeline_config.get("router", {})
    device = str(hw_router_cfg.get("device", "cpu"))
    blur_thr = float(router_cfg.get("laplacian_blur_threshold", 80.0))
    conf_thr = float(router_cfg.get("confidence_threshold", 0.65))
    resolved_ckpt = str(checkpoint_dir.resolve()) if checkpoint_dir else ""
    key = (resolved_ckpt, device, blur_thr, conf_thr)
    with _SHARED_ROUTER_LOCK:
        cached = _SHARED_ROUTERS.get(key)
        if cached is not None:
            return cached
        router = AdaptiveMultimodalRouter(
            model_name=str(hw_router_cfg.get("model_name", "uitnlp/visobert")),
            device=device,
            blur_threshold=blur_thr,
            confidence_threshold=conf_thr,
            checkpoint_dir=checkpoint_dir if (checkpoint_dir and checkpoint_dir.exists()) else None,
        )
        router.load_checkpoint()
        _SHARED_ROUTERS[key] = router
        return router


def _release_accelerate_hooks(pipe: Any) -> None:
    """Safely detaches accelerate offload hooks before unloading 4-bit models."""
    remove_fn = None
    try:
        from accelerate.hooks import remove_hook_from_submodules

        remove_fn = remove_hook_from_submodules
    except ImportError:
        return
    for eng in list(getattr(pipe, "_engines", {}).values()):
        model = getattr(eng, "_model", None)
        if model is not None:
            try:
                remove_fn(model)
            except Exception:
                pass
    vqe_eng = getattr(getattr(pipe, "vqe", None), "_engine", None)
    if vqe_eng is not None and getattr(vqe_eng, "_model", None) is not None:
        try:
            remove_fn(vqe_eng._model)
        except Exception:
            pass


class MultimodalAssistantService:
    """Facade wrapping P and B0/B1/B2 systems for REST API & Web UI serving."""

    def __init__(
        self,
        mode: str = "local_verify",
        hardware_profile_name: str | None = None,
        use_hf_retriever: bool = False,
        telemetry_path: Path | str | None = "experiments/app_telemetry.jsonl",
        enable_web_search: bool = True,
    ) -> None:
        self.storage_config = get_active_storage_config()
        self.mode = mode
        self.hardware_profile = detect_hardware_profile(hardware_profile_name)
        if self.mode == "live_engine":
            _configure_windows_live_engine_safety(self.hardware_profile)
        self.use_hf_retriever = use_hf_retriever
        self.enable_web_search = bool(enable_web_search)
        self._lock = threading.Lock()
        self._sessions_lock = threading.Lock()
        self._session_turns: dict[str, tuple[threading.Lock, int]] = {}
        self.warmup_report: dict[str, Any] = {"warmed_up": False, "total_ms": 0.0, "stages": {}}

        eff_tel = telemetry_path if telemetry_path != "experiments/app_telemetry.jsonl" else self.storage_config.telemetry_jsonl
        t_path = (
            (PROJECT_ROOT / eff_tel)
            if (eff_tel and not Path(eff_tel).is_absolute())
            else (Path(eff_tel) if eff_tel else None)
        )
        self.telemetry_store = TelemetryStore(log_path=t_path)

        # Initialize VnCoreNLP directly from E:-drive models/vncorenlp before building retriever
        ensure_vncorenlp_on_e_drive(self.storage_config)

        p_cfg = load_yaml(PROJECT_ROOT / "configs/p_proposed_system.yaml")
        self.retriever = _get_shared_retriever(
            pipeline_config=p_cfg,
            hardware_profile=self.hardware_profile,
            qdrant_dir=self.storage_config.qdrant_local_dir,
            chunks_path=self.storage_config.chunks_jsonl,
            use_hf_models=use_hf_retriever,
        )
        self.stt = VietnameseHardwareSTT(
            model_name=str(
                self.hardware_profile.get("stt", {}).get("model_name", "vinai/PhoWhisper-small")
            ),
            device=str(self.hardware_profile.get("stt", {}).get("device", "cpu")),
            local_model_dir=self.storage_config.stt_local_dir,
        )
        shared_router = _get_shared_router(
            hardware_profile=self.hardware_profile,
            pipeline_config=p_cfg,
            checkpoint_dir=self.storage_config.router_checkpoint_dir,
        )
        self._pipelines: dict[str, Any] = {
            "P": ProposedSystemPipeline(
                hardware_profile=self.hardware_profile,
                retriever=self.retriever,
                router=shared_router,
                mode=self.mode,
                use_hf_retriever=self.use_hf_retriever,
                router_checkpoint_dir=self.storage_config.router_checkpoint_dir,
                verify_windows_labels=self.mode == "live_engine",
            )
        }
        self.advisor = SmartHardwareAdvisor(
            retriever=self.retriever,
            enable_web_search=self.enable_web_search,
            retrieval_lock=self._lock,
        )

    def warmup_all(
        self,
        preload_stt: bool | None = None,
        preload_gpu_llm: bool | None = None,
        gpu_role: str | None = None,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Preloads & warms up VnCoreNLP, Hybrid RAG, Catalog, Router/Blur, STT, and GPU LLM."""
        import gc

        st_cfg = self.storage_config
        profile_preloads_stt = self.hardware_profile.get("stt", {}).get("preload_model", True)
        eff_stt = st_cfg.preload_stt_model and profile_preloads_stt if preload_stt is None else preload_stt
        eff_gpu = st_cfg.preload_gpu_llm if preload_gpu_llm is None else bool(preload_gpu_llm)
        eff_role = str(gpu_role or st_cfg.gpu_warmup_role or "text_llm")

        t_all = time.perf_counter()
        stages: dict[str, Any] = {}

        with self._lock:
            # Stage 1: VnCoreNLP JVM on Drive E:
            if st_cfg.preload_vncorenlp_jvm:
                t1 = time.perf_counter()
                vn_backend = ensure_vncorenlp_on_e_drive(st_cfg)
                self.retriever.tokenizer.tokenize("Bộ vi xử lý Intel Core Ultra 9 285K DDR5")
                stages["vncorenlp"] = {
                    "status": "ready",
                    "backend": vn_backend,
                    "path": str(st_cfg.vncorenlp_dir),
                    "ms": round((time.perf_counter() - t1) * 1000.0, 2),
                }
                if verbose:
                    print(f"  [Preload 1/5] VnCoreNLP ({vn_backend}) -> {stages['vncorenlp']['ms']} ms")

            # Stage 2: Hybrid RAG (BM25 + Dense + Reranker) + 1,650-Product Catalog + SmartHardwareAdvisor
            if st_cfg.preload_catalog_and_rag:
                t2 = time.perf_counter()
                self.retriever.retrieve("Card đồ họa ASUS ROG RTX 5090 32GB", mode="hybrid_rerank", top_n=4)
                self.advisor.try_handle("card mạnh nhất hiện nay", session_id="__startup_warmup__", mode=self.mode)
                self.advisor.memory.delete_session("__startup_warmup__")
                stages["catalog_and_rag"] = {
                    "status": "ready",
                    "products": len(self.advisor.catalog.products),
                    "chunks": len(self.retriever.bm25_index.chunks),
                    "ms": round((time.perf_counter() - t2) * 1000.0, 2),
                }
                if verbose:
                    print(
                        f"  [Preload 2/5] Catalog ({stages['catalog_and_rag']['products']} SP) & Hybrid RAG "
                        f"({stages['catalog_and_rag']['chunks']} chunks) -> {stages['catalog_and_rag']['ms']} ms"
                    )

            # Stage 3: Adaptive Multimodal Router & Laplacian Blur Detector
            if st_cfg.preload_router_and_blur:
                t3 = time.perf_counter()
                pipe_p = self._pipelines["P"]
                fd_w, tmp_w = tempfile.mkstemp(suffix=".png", prefix="warmup_blur_", dir=str(st_cfg.temp_dir))
                os.close(fd_w)
                try:
                    from PIL import Image, ImageDraw

                    img_w = Image.new("RGB", (64, 64), color=(240, 240, 240))
                    drw = ImageDraw.Draw(img_w)
                    for x in range(0, 64, 8):
                        drw.line([(x, 0), (x, 63)], fill=(20, 20, 20), width=2)
                    img_w.save(tmp_w, format="PNG")
                    pipe_p.router.route("Kiểm tra mã linh kiện trên ảnh", image_path=tmp_w)
                finally:
                    try:
                        os.remove(tmp_w)
                    except OSError:
                        pass
                stages["router_and_blur"] = {
                    "status": "ready",
                    "checkpoint_loaded": bool(pipe_p.router._local_bundle is not None or pipe_p.router._classifier is not None),
                    "ms": round((time.perf_counter() - t3) * 1000.0, 2),
                }
                if verbose:
                    print(f"  [Preload 3/5] Adaptive Router & Laplacian Blur -> {stages['router_and_blur']['ms']} ms")

            # Stage 4: GPU 4-Bit LLM + CUDA Forward-Pass Kernel Warm-up FIRST (unfragmented host/GPU memory)
            if self.mode == "live_engine" and eff_gpu:
                t4 = time.perf_counter()
                reclaim_memory(trim_working_set=True)
                try:
                    import torch

                    pipe_p = self._pipelines["P"]
                    avail_c = get_available_commit_mb()
                    role_key = pipe_p.grounded_role if eff_role == "grounded_vlm" else pipe_p.fast_text_role
                    if (
                        self.hardware_profile.get("environment") == "local_edge"
                        and role_key == pipe_p.grounded_role
                        and avail_c < 2600.0
                    ):
                        if avail_c >= 1400.0:
                            role_key = pipe_p.fast_text_role
                        else:
                            raise MemoryError(f"Available Windows commit ({avail_c:.0f} MB) below safe VLM preload threshold")
                    eng = pipe_p._get_engine(role_key)
                    if hasattr(eng, "load"):
                        eng.load()
                    reclaim_memory(trim_working_set=False)
                    if get_available_commit_mb() >= 300.0:
                        eng.generate(
                            system_prompt="Trả lời đúng 1 từ.",
                            user_prompt="Sẵn sàng",
                            image_path=None,
                            max_new_tokens=2,
                            temperature=0.0,
                        )
                    reclaim_memory(trim_working_set=(get_available_commit_mb() < 2000.0))
                    stages["gpu_llm"] = {
                        "status": "ready",
                        "role": role_key,
                        "model_name": getattr(eng, "resolved_model_name", getattr(eng, "model_name", "")),
                        "ms": round((time.perf_counter() - t4) * 1000.0, 2),
                    }
                    if verbose:
                        print(
                            f"  [Preload 4/5] GPU 4-Bit Engine ({stages['gpu_llm']['model_name']}) "
                            f"+ CUDA Warm-up -> {stages['gpu_llm']['ms']} ms"
                        )
                except Exception as exc:
                    stages["gpu_llm"] = {
                        "status": "deferred",
                        "error": repr(exc),
                        "ms": round((time.perf_counter() - t4) * 1000.0, 2),
                    }
                    if verbose:
                        print(f"  [Preload 4/5] GPU Engine preload deferred ({exc!r})")
            else:
                stages["gpu_llm"] = {"status": "skipped", "mode": self.mode}

            # Stage 5: PhoWhisper Speech-to-Text on CPU RAM (local safetensors on Drive E:, 0 MB GPU VRAM)
            if eff_stt:
                t5 = time.perf_counter()
                gc.collect()
                avail_mb = get_available_commit_mb()
                if avail_mb < 900.0:
                    stages["stt_phowhisper"] = {
                        "status": "cached_on_disk_e",
                        "source": str(st_cfg.stt_local_dir),
                        "available_commit_mb": avail_mb,
                        "ms": round((time.perf_counter() - t5) * 1000.0, 2),
                    }
                    if verbose:
                        print(
                            f"  [Preload 5/5] PhoWhisper STT sẵn sàng Safetensors trên ổ E: ({st_cfg.stt_local_dir.name}) "
                            f"[Giữ {avail_mb:.0f} MB Virtual Commit dự phòng do pagefile ổ C: gần đầy]"
                        )
                else:
                    try:
                        stt_res = self.stt.preload()
                        stages["stt_phowhisper"] = {"status": "ready", **stt_res}
                        if verbose:
                            print(
                                f"  [Preload 5/5] PhoWhisper STT ({self.stt.model_name} on {self.stt.device}) "
                                f"-> {stt_res['warmup_ms']} ms"
                            )
                    except Exception as exc:
                        stages["stt_phowhisper"] = {
                            "status": "deferred",
                            "error": repr(exc),
                            "ms": round((time.perf_counter() - t5) * 1000.0, 2),
                        }
                        if verbose:
                            print(f"  [Preload 5/5] PhoWhisper STT deferred ({exc!r})")
            else:
                stages["stt_phowhisper"] = {"status": "skipped"}

        total_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
        self.warmup_report = {
            "warmed_up": True,
            "total_ms": total_ms,
            "stages": stages,
        }
        return self.warmup_report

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

    def public_health(self) -> dict[str, Any]:
        """Minimal public health check without exposing internal hardware/model stack."""
        return {"status": "ok"}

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
            "stt_loaded": self.stt.is_loaded,
            "storage_root": str(self.storage_config.root_dir),
            "warmed_up": bool(self.warmup_report.get("warmed_up")),
            "supported_variants": ["P", "B1", "B2", "B0"],
            "memory_mb": get_process_memory_mb(),
        }

    def telemetry(self) -> dict[str, Any]:
        return self.telemetry_store.summary()

    @staticmethod
    def _load_json_safe(rel_path: str) -> dict[str, Any] | None:
        target = PROJECT_ROOT / rel_path
        if not target.is_file():
            return None
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def get_allowed_figures(self) -> list[str]:
        fig_dir = PROJECT_ROOT / "experiments/figures"
        if not fig_dir.is_dir():
            return []
        return sorted(p.name for p in fig_dir.glob("*.png") if p.is_file())

    def resolve_figure_path(self, filename: str) -> Path | None:
        if not filename or Path(filename).name != filename or not filename.endswith(".png"):
            return None
        allowed = set(self.get_allowed_figures())
        if filename not in allowed:
            return None
        return PROJECT_ROOT / "experiments/figures" / filename

    def admin_overview(self) -> dict[str, Any]:
        """Aggregates live diagnostics, corpus EDA stats, and experimental benchmarks for Admin Web 2."""
        import torch

        test_file = PROJECT_ROOT / "data/test_gold_frozen/test_gold_v1.jsonl"
        chk_file = PROJECT_ROOT / "data/test_gold_frozen/checksums.sha256"
        sha_verified = False
        sha_digest = None
        try:
            if test_file.is_file() and chk_file.is_file():
                sha_verified = verify_frozen_test_set(test_file, chk_file)
                sha_digest = compute_sha256(test_file)
        except Exception:
            sha_verified = False

        gpu_info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info.update(
                {
                    "device_name": props.name,
                    "total_vram_gb": round(props.total_memory / (1024.0 ** 3), 2),
                }
            )

        return {
            "system_health": self.health(),
            "storage_config": self.storage_config.to_summary_dict(),
            "warmup_report": self.warmup_report,
            "gpu_info": gpu_info,
            "frozen_test_integrity": {
                "sha256_verified": sha_verified,
                "sha256_digest": sha_digest,
                "test_split_counts": {"T1": 150, "T2": 150, "T3a": 50, "T3b": 50, "total": 400},
            },
            "live_telemetry": self.telemetry(),
            "active_ram_sessions": len(self.list_public_sessions()),
            "corpus_manifest": self._load_json_safe("data/raw_specs/corpus_manifest.json"),
            "chunking_stats": self._load_json_safe("data/processed_chunks/chunking_stats.json"),
            "router_dataset_manifest": self._load_json_safe("data/train_val_router/router_dataset_manifest.json"),
            "router_report": self._load_json_safe("experiments/WP4_1_router_training/router_train_val_report.json"),
            "retrieval_validation": self._load_json_safe("experiments/WP3_2_retrieval_validation/retrieval_grid_search.json"),
            "master_benchmark": self._load_json_safe("experiments/master_benchmark_summary.json"),
            "live_sanity_20": self._load_json_safe("experiments/P_proposed_system_sanity_live_20/metrics_summary.json"),
            "edge_stress_test": self._load_json_safe("experiments/WP5_3_edge_stress_test/edge_stress_test.json"),
            "stt_benchmark": self._load_json_safe("experiments/WP5_4_stt_benchmark/stt_wer_report.json"),
            "error_analysis": self._load_json_safe("experiments/WP6_2_error_analysis/error_analysis_summary.json"),
            "figures": self.get_allowed_figures(),
        }

    def list_public_sessions(self) -> list[dict[str, Any]]:
        """Lists active RAM-only conversation threads for the Gemini-style sidebar."""
        return self.advisor.memory.list_sessions()

    def get_public_session(self, session_id: str) -> dict[str, Any] | None:
        """Returns stored message history for an in-memory conversation thread."""
        return self.advisor.memory.get_session_history(session_id)

    def delete_public_session(self, session_id: str) -> bool:
        """Removes a single RAM-only conversation thread."""
        return self.advisor.memory.delete_session(session_id)

    def clear_all_public_sessions(self) -> int:
        """Clears all active RAM-only conversation threads and returns removed count."""
        count = len(self.advisor.memory.list_sessions())
        self.advisor.memory.clear_all_sessions()
        return count

    def get_catalog_item(self, identifier: str) -> dict[str, Any] | None:
        """Looks up a single hardware datasheet & VND reference price by doc_id, SKU, or name."""
        prod = self.advisor.catalog.lookup_item(identifier)
        return prod.to_public_dict() if prod is not None else None

    def search_catalog(
        self,
        query: str = "",
        category: str | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Searches the 1,650-product catalog for interactive inspection."""
        items = self.advisor.catalog.search_items(query=query, category=category, limit=limit)
        return [p.to_public_dict() for p in items]

    def public_chat(
        self,
        query_text: str = "",
        image_bytes: bytes | None = None,
        image_filename: str | None = None,
        audio_bytes: bytes | None = None,
        audio_filename: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Public Chatbot endpoint returning ONLY clean Q&A + minimal product references."""
        full = self.chat(
            query_text=query_text,
            image_bytes=image_bytes,
            image_filename=image_filename,
            audio_bytes=audio_bytes,
            audio_filename=audio_filename,
            session_id=session_id,
            system_variant="P",
            record_history=True,
        )
        clean_citations = [
            {
                "doc_id": c.get("doc_id"),
                "product_name": c.get("product_name"),
                "sku": c.get("sku"),
                "category": c.get("category"),
            }
            for c in full.get("citations", [])
        ]
        stt_obj = full.get("stt")
        stt_transcript = str(stt_obj.get("normalized_text") or "") if isinstance(stt_obj, dict) and audio_bytes else ""
        out_payload: dict[str, Any] = {
            "session_id": full["session_id"],
            "query_text": full["query_text"],
            "answer": full["answer"],
            "citations": clean_citations,
            "suggestions": full.get("suggestions", []),
            "timestamp_utc": full["timestamp_utc"],
        }
        if stt_transcript:
            out_payload["stt_transcript"] = stt_transcript
        return out_payload

    def stream_public_chat(
        self,
        query_text: str = "",
        image_bytes: bytes | None = None,
        image_filename: str | None = None,
        audio_bytes: bytes | None = None,
        audio_filename: str | None = None,
        session_id: str | None = None,
    ) -> Any:
        """Yields Server-Sent Event `(event_name, payload_dict)` pairs for progressive UI streaming."""
        if audio_bytes:
            yield ("status", {"stage": "stt", "message": "Đang nhận diện giọng nói tiếng Việt – Anh (PhoWhisper)..."})
        elif image_bytes:
            yield ("status", {"stage": "vqe", "message": "Đang phân tích ảnh linh kiện (VQE) & truy xuất Hybrid RAG..."})
        else:
            yield ("status", {"stage": "rag", "message": "Đang đối chiếu ngữ cảnh phiên & kho 1.650 linh kiện..."})

        payload = self.public_chat(
            query_text=query_text,
            image_bytes=image_bytes,
            image_filename=image_filename,
            audio_bytes=audio_bytes,
            audio_filename=audio_filename,
            session_id=session_id,
        )
        ans = str(payload.get("answer") or "")
        if ans:
            yield ("status", {"stage": "gen", "message": "Đang xuất câu trả lời..."})
            chunk_size = 42
            pos = 0
            n_len = len(ans)
            while pos < n_len:
                nxt = min(n_len, pos + chunk_size)
                if nxt < n_len:
                    nl = ans.find("\n", pos, nxt + 18)
                    sp = ans.rfind(" ", pos + 12, min(n_len, nxt + 12))
                    if nl != -1 and nl >= pos:
                        nxt = nl + 1
                    elif sp > pos:
                        nxt = sp + 1
                yield ("delta", {"text": ans[pos:nxt]})
                pos = nxt
        yield ("done", payload)

    @contextmanager
    def _session_turn(self, session_id: str):
        with self._sessions_lock:
            if session_id in self._session_turns:
                lock, users = self._session_turns[session_id]
            else:
                lock, users = threading.Lock(), 0
            self._session_turns[session_id] = (lock, users + 1)
        try:
            with lock:
                yield
        finally:
            with self._sessions_lock:
                _, users = self._session_turns[session_id]
                if users == 1:
                    del self._session_turns[session_id]
                else:
                    self._session_turns[session_id] = (lock, users - 1)

    def chat(
        self,
        query_text: str = "",
        image_bytes: bytes | None = None,
        image_filename: str | None = None,
        audio_bytes: bytes | None = None,
        audio_filename: str | None = None,
        session_id: str | None = None,
        system_variant: str = "P",
        record_history: bool = False,
    ) -> dict[str, Any]:
        """Handles multimodal user query (text + optional image + optional audio)."""
        sid = session_id or "default"
        with self._session_turn(sid):
            return self._chat_in_session(query_text, image_bytes, image_filename, audio_bytes, audio_filename,
                                         sid, system_variant, record_history)

    def _add_gpu_reference_matches(self, image: Path, query: str, result: dict[str, Any]) -> None:
        if result.get("route_state") != "VISUAL_REQUIRED":
            return
        vqe = result.get("vqe") or {}
        label = vqe.get("label_text")
        if not label and result.get("execution_mode", self.mode) == "local_verify":
            label = " ".join(str(vqe[field]) for field in ("ocr_text", "model_code") if vqe.get(field))
        series = set(self.advisor._extract_series_mentions(label)) if label else set()
        component = str(vqe.get("component_type") or "").casefold().replace("_", " ")
        exact = self.advisor._visual_gpu_skus(label) if label else {}
        gpu_terms = ("gpu", "graphics card", "card đồ họa", "card màn hình", "vga")
        cue = component or query.casefold()
        is_gpu_cue = bool(exact or series or any(kind in cue for kind in gpu_terms))
        manifest_path = PROJECT_ROOT / "data/raw_specs/product_images/manifest.jsonl"
        cache_dir = self.storage_config.hf_cache_dir / "hub"

        if is_gpu_cue:
            result["gpu_reference_checked"] = True
            if label:
                result["gpu_ocr_text"] = label
            if exact:
                return
            started = time.perf_counter()
            try:
                gpu_matches = gpu_image_search.search(
                    image,
                    self.storage_config.root_dir / gpu_image_search.INDEX_NAME,
                    manifest_path,
                    cache_dir,
                    series=series,
                )
                if not gpu_matches and series:
                    gpu_matches = gpu_image_search.search(
                        image,
                        self.storage_config.root_dir / gpu_image_search.INDEX_NAME,
                        manifest_path,
                        cache_dir,
                        series=set(),
                    )
                result["gpu_reference_candidates"] = gpu_matches
            except FileNotFoundError:
                return
            except (ImportError, OSError, ValueError, RuntimeError, KeyError, MemoryError, BadZipFile, EOFError):
                logger.warning("GPU reference index unavailable", exc_info=True)
            finally:
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                result.setdefault("latency_vram", {}).setdefault("extra_phases_ms", {})["gpu_image_search"] = elapsed
                if "t_total_ms" in result["latency_vram"]:
                    result["latency_vram"]["t_total_ms"] = round(result["latency_vram"]["t_total_ms"] + elapsed, 2)
            return

        # All-category visual reference search (CPU, Mainboard, RAM, Storage, PSU, Cooling, Case, IoT, Peripherals)
        all_index = self.storage_config.root_dir / gpu_image_search.ALL_INDEX_NAME
        if not all_index.is_file() or not manifest_path.is_file():
            return
        cat_map = {
            "cpu": "CPU", "vi xử lý": "CPU", "processor": "CPU",
            "mainboard": "Mainboard", "motherboard": "Mainboard", "bo mạch chủ": "Mainboard",
            "ram": "RAM", "memory": "RAM",
            "ssd": "Storage", "nvme": "Storage", "storage": "Storage", "ổ cứng": "Storage",
            "psu": "PSU", "power supply": "PSU", "nguồn": "PSU",
            "cooler": "Cooling", "cooling": "Cooling", "tản nhiệt": "Cooling", "aio": "Cooling",
            "case": "Case", "chassis": "Case", "vỏ máy": "Case",
            "iot": "IoT", "sbc": "IoT", "mcu": "IoT", "jetson": "IoT", "esp32": "IoT", "raspberry": "IoT",
            "monitor": "Monitor", "màn hình": "Monitor",
            "keyboard": "Keyboard", "bàn phím": "Keyboard",
            "mouse": "Mouse", "chuột": "Mouse",
            "headset": "Headset", "tai nghe": "Headset",
        }
        hint_cat = next((cat for kw, cat in cat_map.items() if kw in cue), None)
        started = time.perf_counter()
        try:
            matches = gpu_image_search.search_all_categories(
                image,
                all_index,
                manifest_path,
                cache_dir,
                category=hint_cat,
                limit=3,
            )
            if not matches and hint_cat is not None:
                matches = gpu_image_search.search_all_categories(
                    image,
                    all_index,
                    manifest_path,
                    cache_dir,
                    category=None,
                    limit=3,
                )
            if matches:
                if str(matches[0].get("category") or "").upper() == "GPU":
                    result["gpu_reference_checked"] = True
                    result["gpu_reference_candidates"] = matches
                    if label:
                        result["gpu_ocr_text"] = label
                else:
                    result["product_reference_checked"] = True
                    result["product_reference_candidates"] = matches
        except (FileNotFoundError, ImportError, OSError, ValueError, RuntimeError, KeyError, MemoryError, BadZipFile, EOFError):
            logger.warning("All-category product image index unavailable", exc_info=True)
        finally:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            result.setdefault("latency_vram", {}).setdefault("extra_phases_ms", {})["product_image_search"] = elapsed
            if "t_total_ms" in result["latency_vram"]:
                result["latency_vram"]["t_total_ms"] = round(result["latency_vram"]["t_total_ms"] + elapsed, 2)

    def _chat_in_session(
        self,
        query_text: str,
        image_bytes: bytes | None,
        image_filename: str | None,
        audio_bytes: bytes | None,
        audio_filename: str | None,
        session_id: str,
        system_variant: str,
        record_history: bool,
    ) -> dict[str, Any]:
        tmp_files: list[str] = []
        generation: dict[str, Any] = {
            "advisor_calls": 0, "advisor_completed": 0, "latency_ms": 0.0,
            "peak_vram_gb": None, "fallback": None, "gpu_wait_ms": 0.0,
        }
        try:
            effective_query = (query_text or "").strip()
            stt_info: dict[str, Any] | None = None

            if audio_bytes:
                suffix = Path(audio_filename or "audio.wav").suffix or ".wav"
                fd, tmp_audio = tempfile.mkstemp(
                    suffix=suffix,
                    prefix="chat_aud_",
                    dir=str(self.storage_config.temp_dir),
                )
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
                downscaled_img: Image.Image | None = None
                try:
                    with Image.open(BytesIO(image_bytes)) as uploaded:
                        if uploaded.width * uploaded.height > 25_000_000:
                            raise InvalidImageError("Ảnh vượt giới hạn 25 megapixel. Bạn gửi ảnh nhỏ hơn nhé.")
                        uploaded.load()
                        if max(uploaded.width, uploaded.height) > MAX_INGRESS_IMAGE_DIM:
                            downscaled_img = ImageOps.exif_transpose(uploaded).convert("RGB")
                            downscaled_img.thumbnail(
                                (MAX_INGRESS_IMAGE_DIM, MAX_INGRESS_IMAGE_DIM),
                                Image.Resampling.LANCZOS,
                            )
                except (OSError, Image.DecompressionBombError) as exc:
                    if downscaled_img is not None:
                        downscaled_img.close()
                    raise InvalidImageError("Không đọc được tệp ảnh. Bạn thử gửi lại ảnh JPEG hoặc PNG nhé.") from exc
                raw_suffix = Path(image_filename or "upload.png").suffix or ".png"
                suffix = ".jpg" if downscaled_img is not None else raw_suffix
                fd, tmp_img = tempfile.mkstemp(
                    suffix=suffix,
                    prefix="chat_img_",
                    dir=str(self.storage_config.temp_dir),
                )
                os.close(fd)
                if downscaled_img is not None:
                    try:
                        downscaled_img.save(tmp_img, format="JPEG", quality=92, optimize=True)
                    finally:
                        downscaled_img.close()
                else:
                    Path(tmp_img).write_bytes(image_bytes)
                tmp_files.append(tmp_img)
                img_path = tmp_img

            variant = system_variant.upper() if system_variant else "P"
            suggestions: list[str] = []
            standalone_query = effective_query
            was_rewritten = False
            advisor_res: dict[str, Any] | None = None
            if variant == "P" and img_path is None:
                standalone_query, was_rewritten = self.advisor.memory.rewrite_query_if_needed(session_id, effective_query)
                llm_fn = None
                if self.mode == "live_engine":
                    def _call_fast_llm(sys_p: str, usr_p: str, max_tok: int) -> str:
                        waiting = time.perf_counter()
                        with self._lock:
                            import torch

                            generation["gpu_wait_ms"] += round((time.perf_counter() - waiting) * 1000, 2)
                            pipe = self._get_pipeline(variant)
                            generation["advisor_calls"] += 1
                            started = time.perf_counter()
                            if torch.cuda.is_available():
                                torch.cuda.reset_peak_memory_stats()
                            try:
                                answer = pipe._get_engine(pipe.fast_text_role).generate(
                                    system_prompt=sys_p,
                                    user_prompt=usr_p,
                                    image_path=None,
                                    max_new_tokens=max_tok,
                                    temperature=0.0,
                                )
                                generation["advisor_completed"] += 1
                                return answer
                            except (RuntimeError, OSError, MemoryError) as exc:
                                generation["fallback"] = "engine_error"
                                if _is_resource_exhaustion_error(exc):
                                    generation["fallback"] = "resource_exhaustion"
                                    if torch.cuda.is_available():
                                        torch.cuda.empty_cache()
                                    return ""
                                raise
                            finally:
                                generation["latency_ms"] += round((time.perf_counter() - started) * 1000, 2)
                                if torch.cuda.is_available():
                                    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 4)
                                    generation["peak_vram_gb"] = max(peak, generation["peak_vram_gb"] or 0)
                    llm_fn = _call_fast_llm
                advisor_res = self.advisor.try_handle(standalone_query, session_id, self.mode, llm_callable=llm_fn)

            if advisor_res is not None:
                result = advisor_res
                if generation["fallback"] is None:
                    generation["fallback"] = result.get("generation_fallback")
                suggestions = list(result.get("suggestions", []))
            else:
                waiting = time.perf_counter()
                with self._lock:
                    generation["gpu_wait_ms"] = round((time.perf_counter() - waiting) * 1000, 2)
                    pipe = self._get_pipeline(variant)

                    def _run_pipe_guarded(q_txt: str, im_p: str | None) -> dict[str, Any]:
                        vqe_obj = getattr(pipe, "vqe", None)
                        if (
                            im_p is not None
                            and getattr(pipe, "mode", None) == "live_engine"
                            and self.hardware_profile.get("environment") == "local_edge"
                        ):
                            vlm_eng = getattr(vqe_obj, "_engine", None)
                            vlm_already_loaded = getattr(vlm_eng, "_model", None) is not None
                            if not vlm_already_loaded:
                                self.stt.unload()
                                gpu_image_search.clear_cache(include_index=False)
                                _release_accelerate_hooks(pipe)
                                if hasattr(pipe, "_unload_other_engines"):
                                    pipe._unload_other_engines(keep_role=getattr(pipe, "vqe_role", None))
                                reclaim_memory(trim_working_set=True)
                                if get_available_commit_mb() < 2600.0:
                                    generation["fallback"] = "low_commit_visual_fastpath"
                                    prev_m = pipe.mode
                                    prev_vm = getattr(vqe_obj, "mode", None)
                                    pipe.mode = "local_verify"
                                    if vqe_obj is not None:
                                        vqe_obj.mode = "local_verify"
                                    try:
                                        return pipe.run_query(query_text=q_txt, image_path=im_p)
                                    finally:
                                        pipe.mode = prev_m
                                        if vqe_obj is not None and prev_vm is not None:
                                            vqe_obj.mode = prev_vm
                        try:
                            return pipe.run_query(query_text=q_txt, image_path=im_p)
                        except (RuntimeError, OSError, MemoryError) as exc:
                            if not _is_resource_exhaustion_error(exc) or not hasattr(pipe, "mode"):
                                raise
                            _release_accelerate_hooks(pipe)
                            pipe.close()
                            reclaim_memory(trim_working_set=True)
                            generation["fallback"] = "pipeline_resource_exhaustion"
                            prev_mode = pipe.mode
                            prev_vqe_mode = getattr(vqe_obj, "mode", None)
                            pipe.mode = "local_verify"
                            if vqe_obj is not None:
                                vqe_obj.mode = "local_verify"
                            try:
                                return pipe.run_query(query_text=q_txt, image_path=im_p)
                            finally:
                                pipe.mode = prev_mode
                                if vqe_obj is not None and prev_vqe_mode is not None:
                                    vqe_obj.mode = prev_vqe_mode

                    result = _run_pipe_guarded(standalone_query, img_path)
                    # Rescue sharp hardware photos whose casual caption ("cái này là gì?") tripped text OOD router
                    if (
                        variant == "P"
                        and img_path is not None
                        and result.get("route_state") == "BLURRY_OR_IRRELEVANT"
                        and result.get("blur_score") is not None
                        and float(result["blur_score"]) >= float(getattr(pipe, "blur_threshold", 80.0))
                    ):
                        rescued = _run_pipe_guarded(
                            f"Nhận diện thông số kỹ thuật linh kiện card đồ họa mainboard CPU RAM nguồn trong ảnh: {effective_query}",
                            img_path,
                        )
                        if rescued.get("route_state") != "BLURRY_OR_IRRELEVANT":
                            result = rescued
                    if variant == "P":
                        if img_path is None:
                            suggestions = self.advisor.postprocess_standard_rag(
                                standalone_query,
                                session_id or "default",
                                result,
                            )
                if variant == "P" and img_path is not None:
                    self._add_gpu_reference_matches(Path(img_path), effective_query, result)
                    if (
                        self.mode == "live_engine"
                        and self.hardware_profile.get("environment") == "local_edge"
                        and get_available_commit_mb() < 2000.0
                    ):
                        gpu_image_search.clear_cache(include_index=False)
                    suggestions = self.advisor.postprocess_multimodal_result(
                        effective_query, session_id or "default", result,
                    )

            citations = (
                []
                if "chưa có thông tin chính xác" in str(result.get("answer", "")).lower()
                else [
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
            )

            scores = [float(c["rerank_score"]) for c in citations if c.get("rerank_score") is not None]
            top_rerank = round(max(scores), 4) if scores else None
            ctx_tokens = sum(len(str(t).split()) for t in result.get("retrieved_texts", []))
            mname = str(result.get("model_name") or "")
            if "web_search" in mname or "Kết quả tra cứu" in str(result.get("answer", "")):
                ctx_source = "web_search"
            elif "chưa có thông tin chính xác" in str(result.get("answer", "")).lower():
                ctx_source = "refusal"
            elif advisor_res is not None:
                ctx_source = "smart_advisor"
            else:
                ctx_source = "hybrid_rag"

            debug_trace = {
                "raw_query": effective_query,
                "rewritten_query": standalone_query,
                "query_rewritten": was_rewritten,
                "route_state": result.get("route_state") or "BASELINE",
                "router_confidence": result.get("router_confidence"),
                "context_source": ctx_source,
                "top_rerank_score": top_rerank,
                "approx_context_tokens": ctx_tokens,
                "model_name": result.get("model_name"),
                "answer_preview": str(result.get("answer", ""))[:180],
            }

            payload = {
                "session_id": session_id or "default",
                "system_variant": variant,
                "query_text": effective_query,
                "route_state": result.get("route_state") or "BASELINE",
                "router_confidence": result.get("router_confidence"),
                "blur_score": result.get("blur_score"),
                "vqe": result.get("vqe"),
                "gpu_reference_candidates": result.get("gpu_reference_candidates", []),
                "enriched_query": result.get("enriched_query"),
                "answer": result["answer"],
                "citations": citations,
                "suggestions": suggestions,
                "stt": stt_info,
                "latency_vram": result["latency_vram"],
                "model_name": result.get("model_name"),
                "hardware_profile": self.hardware_profile.get("profile_name"),
                "debug_trace": debug_trace,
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
                    "rewritten_query": standalone_query[:120],
                    "query_rewritten": was_rewritten,
                    "context_source": ctx_source,
                    "hardware_profile": payload["hardware_profile"],
                    "execution_mode": result.get("execution_mode", self.mode),
                    "model_name": result.get("model_name"),
                    "quantization": result.get("quantization"),
                    "verified_visual_model": result.get("verified_visual_model"),
                    "visual_retrieved_doc_ids": result.get("visual_retrieved_doc_ids"),
                    "generation": generation,
                    "top_rerank_score": top_rerank,
                    "approx_context_tokens": ctx_tokens,
                }
            )
            if record_history:
                self.advisor.memory.append_ui_exchange(
                    session_id=payload["session_id"],
                    user_text=effective_query,
                    assistant_payload=payload,
                    has_image=bool(image_bytes),
                    image_filename=image_filename or "",
                )
            return payload
        finally:
            for p in tmp_files:
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            if self.mode == "live_engine" and (
                image_bytes is not None
                or audio_bytes is not None
                or generation.get("advisor_calls", 0) > 0
            ):
                reclaim_memory(trim_working_set=(get_available_commit_mb() < 2000.0))

    def close(self) -> None:
        self.advisor.memory.clear_all_sessions()
        if hasattr(self.advisor.web_searcher, "clear_cache"):
            self.advisor.web_searcher.clear_cache()
        self.stt.unload()
        gpu_image_search.clear_cache(include_index=True)
        with self._lock:
            for pipe in self._pipelines.values():
                _release_accelerate_hooks(pipe)
                pipe.close()
            self._pipelines.clear()
        reclaim_memory(trim_working_set=True)
