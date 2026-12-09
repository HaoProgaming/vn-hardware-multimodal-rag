"""Centralized E:-Drive Storage Configuration & Environment Bootstrapper.

Loads `configs/storage_paths.yaml` (or `VN_RAG_STORAGE_ROOT` override), creates all
required cache/temp/model directories on Drive E:, redirects `HF_HOME`, `TORCH_HOME`,
`PIP_CACHE_DIR`, `TMP`/`TEMP`, and `tempfile.tempdir` away from Drive C:, and
ensures VnCoreNLP loads from `models/vncorenlp` on Drive E:.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORAGE_CONFIG_PATH = PROJECT_ROOT / "configs" / "storage_paths.yaml"


@dataclass(frozen=True)
class StorageConfig:
    """Resolved absolute paths and startup preload flags for the entire application."""

    config_path: Path
    root_dir: Path
    hf_cache_dir: Path
    torch_cache_dir: Path
    pip_cache_dir: Path
    temp_dir: Path
    logs_dir: Path
    vncorenlp_dir: Path
    stt_local_dir: Path
    router_checkpoint_dir: Path
    qdrant_local_dir: Path
    chunks_jsonl: Path
    telemetry_jsonl: Path
    preload_enabled: bool
    preload_catalog_and_rag: bool
    preload_vncorenlp_jvm: bool
    preload_router_and_blur: bool
    preload_stt_model: bool
    preload_gpu_llm: bool
    gpu_warmup_role: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "config_path": str(self.config_path),
            "root_dir": str(self.root_dir),
            "hf_cache_dir": str(self.hf_cache_dir),
            "torch_cache_dir": str(self.torch_cache_dir),
            "pip_cache_dir": str(self.pip_cache_dir),
            "temp_dir": str(self.temp_dir),
            "logs_dir": str(self.logs_dir),
            "vncorenlp_dir": str(self.vncorenlp_dir),
            "router_checkpoint_dir": str(self.router_checkpoint_dir),
            "qdrant_local_dir": str(self.qdrant_local_dir),
            "preload_enabled": self.preload_enabled,
            "gpu_warmup_role": self.gpu_warmup_role,
        }


_ACTIVE_STORAGE_CONFIG: StorageConfig | None = None


def _resolve_path(raw: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()


def load_storage_config(config_path: Path | str | None = None) -> StorageConfig:
    """Loads `configs/storage_paths.yaml` with environment variable override support."""
    cfg_file = Path(config_path) if config_path else DEFAULT_STORAGE_CONFIG_PATH
    raw_data: dict[str, Any] = {}
    if cfg_file.is_file():
        with cfg_file.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                raw_data = loaded

    st_sec = raw_data.get("storage", {}) if isinstance(raw_data.get("storage"), dict) else {}
    res_sec = raw_data.get("resources", {}) if isinstance(raw_data.get("resources"), dict) else {}
    pre_sec = raw_data.get("startup_preload", {}) if isinstance(raw_data.get("startup_preload"), dict) else {}

    env_root = os.environ.get("VN_RAG_STORAGE_ROOT", "").strip()
    if env_root:
        root_dir = _resolve_path(env_root)
        hf_dir = root_dir / "hf_cache"
        torch_dir = root_dir / "torch_cache"
        pip_dir = root_dir / "pip_cache"
        tmp_dir = root_dir / "tmp"
        logs_dir = root_dir / "logs"
    else:
        root_dir = _resolve_path(st_sec.get("root_dir", "./storage"))
        hf_dir = _resolve_path(st_sec.get("hf_cache_dir", "./storage/hf_cache"))
        torch_dir = _resolve_path(st_sec.get("torch_cache_dir", "./storage/torch_cache"))
        pip_dir = _resolve_path(st_sec.get("pip_cache_dir", "./storage/pip_cache"))
        tmp_dir = _resolve_path(st_sec.get("temp_dir", "./storage/tmp"))
        logs_dir = _resolve_path(st_sec.get("logs_dir", "./storage/logs"))

    return StorageConfig(
        config_path=cfg_file.resolve(),
        root_dir=root_dir,
        hf_cache_dir=hf_dir,
        torch_cache_dir=torch_dir,
        pip_cache_dir=pip_dir,
        temp_dir=tmp_dir,
        logs_dir=logs_dir,
        vncorenlp_dir=_resolve_path(res_sec.get("vncorenlp_dir", "./models/vncorenlp")),
        stt_local_dir=_resolve_path(res_sec.get("stt_local_dir", "./models/phowhisper_small_safetensors")),
        router_checkpoint_dir=_resolve_path(res_sec.get("router_checkpoint_dir", "./models/router_local_v1")),
        qdrant_local_dir=_resolve_path(res_sec.get("qdrant_local_dir", "./data/qdrant_local")),
        chunks_jsonl=_resolve_path(res_sec.get("chunks_jsonl", "./data/processed_chunks/hardware_chunks_v1.jsonl")),
        telemetry_jsonl=_resolve_path(res_sec.get("telemetry_jsonl", "./experiments/app_telemetry.jsonl")),
        preload_enabled=bool(pre_sec.get("enabled", True)),
        preload_catalog_and_rag=bool(pre_sec.get("preload_catalog_and_rag", True)),
        preload_vncorenlp_jvm=bool(pre_sec.get("preload_vncorenlp_jvm", True)),
        preload_router_and_blur=bool(pre_sec.get("preload_router_and_blur", True)),
        preload_stt_model=bool(pre_sec.get("preload_stt_model", True)),
        preload_gpu_llm=bool(pre_sec.get("preload_gpu_llm", True)),
        gpu_warmup_role=str(os.environ.get("VN_RAG_GPU_WARMUP_ROLE") or pre_sec.get("gpu_warmup_role", "text_llm")),
    )


def apply_storage_environment(config_path: Path | str | None = None) -> StorageConfig:
    """Ensures all storage folders exist on Drive E: and pins OS/HF/Torch/Temp env vars."""
    global _ACTIVE_STORAGE_CONFIG
    cfg = load_storage_config(config_path=config_path)

    for folder in (
        cfg.root_dir,
        cfg.hf_cache_dir,
        cfg.hf_cache_dir / "hub",
        cfg.torch_cache_dir,
        cfg.pip_cache_dir,
        cfg.temp_dir,
        cfg.logs_dir,
        cfg.vncorenlp_dir,
        cfg.qdrant_local_dir,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cfg.hf_cache_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cfg.hf_cache_dir / "hub")
    os.environ["TORCH_HOME"] = str(cfg.torch_cache_dir)
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(cfg.hf_cache_dir / "sentence_transformers")
    os.environ["XDG_CACHE_HOME"] = str(cfg.root_dir)
    os.environ["PIP_CACHE_DIR"] = str(cfg.pip_cache_dir)
    os.environ["TMP"] = str(cfg.temp_dir)
    os.environ["TEMP"] = str(cfg.temp_dir)
    os.environ["TMPDIR"] = str(cfg.temp_dir)
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("_JAVA_OPTIONS", "-Xmx192m -Xms64m -XX:+UseSerialGC")
    tempfile.tempdir = str(cfg.temp_dir)

    _ACTIVE_STORAGE_CONFIG = cfg
    return cfg


def get_available_commit_mb() -> float:
    """Returns available Windows commit memory (`ullAvailPageFile`) in MiB, or 8192.0 on POSIX."""
    if os.name != "nt":
        return 8192.0
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullAvailPageFile / (1024.0 ** 2), 1)
    except Exception:
        pass
    return 4096.0


def get_process_memory_mb() -> dict[str, float]:
    """Returns current process RSS, private commit, and OS available commit in MiB."""
    avail_commit_mb = get_available_commit_mb()
    rss_mb = 0.0
    commit_mb = 0.0
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), wintypes.DWORD]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                rss_mb = round(pmc.WorkingSetSize / (1024.0 ** 2), 1)
                commit_mb = round(pmc.PagefileUsage / (1024.0 ** 2), 1)
        except Exception:
            pass
    return {"rss_mb": rss_mb, "commit_mb": commit_mb, "avail_commit_mb": avail_commit_mb}


def reclaim_memory(trim_working_set: bool = False) -> None:
    """Runs Python GC, clears CUDA cache if loaded, and optionally trims Windows working set."""
    gc.collect()
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
                if hasattr(torch_mod.cuda, "ipc_collect"):
                    torch_mod.cuda.ipc_collect()
        except Exception:
            pass
    if trim_working_set and os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.K32EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            k32.K32EmptyWorkingSet.restype = wintypes.BOOL
            k32.K32EmptyWorkingSet(k32.GetCurrentProcess())
        except Exception:
            pass


def get_active_storage_config() -> StorageConfig:
    """Returns the active `StorageConfig`, initializing it if not yet applied."""
    if _ACTIVE_STORAGE_CONFIG is None:
        return apply_storage_environment()
    return _ACTIVE_STORAGE_CONFIG


def ensure_vncorenlp_on_e_drive(cfg: StorageConfig | None = None) -> str:
    """Initializes VnCoreNLP singleton directly from `models/vncorenlp` on Drive E:."""
    st_cfg = cfg or get_active_storage_config()
    jar_file = st_cfg.vncorenlp_dir / "VnCoreNLP-1.2.jar"
    if not jar_file.is_file():
        return "missing_jar"

    from src.retrieval.vn_tokenizer import HardwareVietnameseTokenizer, _GLOBAL_VNCORENLP_CACHE

    tok = HardwareVietnameseTokenizer(vncorenlp_dirs=[st_cfg.vncorenlp_dir], use_vncorenlp=True)
    if tok._segmenter is not None:
        # Alias legacy D:/NLP/vncorenlp_model key to the already-loaded E:-drive segmenter singleton
        legacy_d = Path("D:/NLP/vncorenlp_model")
        try:
            _GLOBAL_VNCORENLP_CACHE[str(legacy_d.resolve())] = tok._segmenter
        except OSError:
            pass
        # Run 1 dummy warm-up segmentation so JVM JIT is completely warm
        tok.tokenize("Card đồ họa ASUS ROG RTX 5090 32GB GDDR7")
    return tok.backend
