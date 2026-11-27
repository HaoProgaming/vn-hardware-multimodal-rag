"""Tự động phát hiện cấu hình phần cứng kép (RTX 3050 4GB vs RTX 3090 24GB) và dọn VRAM."""

from __future__ import annotations

import gc
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HARDWARE_CONFIG_DIR = PROJECT_ROOT / "configs" / "hardware"


@dataclass(frozen=True)
class GPUInfo:
    """Thông tin GPU thực tế của máy đang chạy."""

    available: bool
    name: str
    vram_gb: float
    driver_version: str
    detection_source: str


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Đọc tệp cấu hình YAML UTF-8."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp YAML: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Cấu trúc YAML không hợp lệ (cần dict): {cfg_path}")
    return data


def detect_gpu_info() -> GPUInfo:
    """Nhận diện GPU qua PyTorch CUDA hoặc fallback qua nvidia-smi."""
    if torch is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        cuda_ver = getattr(torch.version, "cuda", None) or "unknown"
        return GPUInfo(
            available=True,
            name=props.name,
            vram_gb=vram_gb,
            driver_version=f"CUDA {cuda_ver}",
            detection_source="torch.cuda",
        )

    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if output:
            first_line = output.splitlines()[0]
            name, mem_mib, driver = [part.strip() for part in first_line.split(",")[:3]]
            return GPUInfo(
                available=True,
                name=name,
                vram_gb=round(float(mem_mib) / 1024.0, 2),
                driver_version=driver,
                detection_source="nvidia-smi",
            )
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        pass

    return GPUInfo(
        available=False,
        name="CPU-only",
        vram_gb=0.0,
        driver_version="N/A",
        detection_source="fallback",
    )


def select_profile_name(
    gpu_info: GPUInfo,
    preferred_profile: str | None = None,
) -> str:
    """Chọn profile cấu hình phần cứng phù hợp (`local_rtx3050_4gb` hoặc `remote_rtx3090_24gb`)."""
    env_override = os.environ.get("VN_RAG_HARDWARE_PROFILE")
    chosen = preferred_profile or env_override
    if chosen:
        return chosen.removesuffix(".yaml")

    if gpu_info.available and gpu_info.vram_gb >= 15.5 and platform.system().lower() == "linux":
        return "remote_rtx3090_24gb"
    if gpu_info.available and gpu_info.vram_gb >= 15.5:
        return "remote_rtx3090_24gb"
    return "local_rtx3050_4gb"


def detect_hardware_profile(preferred_profile: str | None = None) -> dict[str, Any]:
    """Tải cấu hình YAML phần cứng kèm metadata GPU thực tế được phát hiện."""
    gpu_info = detect_gpu_info()
    profile_name = select_profile_name(gpu_info, preferred_profile=preferred_profile)
    profile_path = HARDWARE_CONFIG_DIR / f"{profile_name}.yaml"
    profile_cfg = load_yaml(profile_path)
    profile_cfg["_detected_gpu"] = {
        "available": gpu_info.available,
        "name": gpu_info.name,
        "vram_gb": gpu_info.vram_gb,
        "driver_version": gpu_info.driver_version,
        "detection_source": gpu_info.detection_source,
        "os": platform.system(),
    }
    profile_cfg["_profile_path"] = str(profile_path)
    return profile_cfg


def clear_vram() -> None:
    """Giải phóng bộ nhớ Python và GPU VRAM giữa các pha suy luận (quan trọng cho 3050 4GB)."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
