"""Công cụ kiểm soát tính tái lập thực nghiệm, xác thực SHA-256 và đo Latency/Peak VRAM."""

from __future__ import annotations

import hashlib
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


DEFAULT_SEED = 42


def set_global_seed(seed: int = DEFAULT_SEED) -> int:
    """Cố định toàn bộ random seed để tối đa hóa tính tái lập thực nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    return seed


def compute_sha256(file_path: Path | str) -> str:
    """Tính mã băm SHA-256 cho một tệp dữ liệu bất kỳ."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp để tính SHA-256: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_frozen_test_set(
    test_file: Path | str,
    checksum_file: Path | str,
) -> bool:
    """Xác thực tính toàn vẹn của Gold Test Set đã đóng băng trước khi chạy Benchmark."""
    test_path = Path(test_file)
    chk_path = Path(checksum_file)
    if not chk_path.is_file():
        raise FileNotFoundError(f"Thiếu tệp checksum đóng băng: {chk_path}")

    actual_hash = compute_sha256(test_path)
    expected_hashes = _parse_checksum_file(chk_path)
    target_name = test_path.name

    expected = expected_hashes.get(target_name) or expected_hashes.get(str(test_path))
    if expected is None:
        raise ValueError(
            f"Không tìm thấy mục '{target_name}' trong tệp checksum: {chk_path}"
        )
    if actual_hash != expected:
        raise RuntimeError(
            f"VI PHẠM TOÀN VẸN TEST SET! SHA-256 không khớp cho {test_path}: "
            f"thực tế={actual_hash}, kỳ vọng={expected}"
        )
    return True


def _parse_checksum_file(checksum_file: Path) -> dict[str, str]:
    """Đọc định dạng chuẩn `sha256sum`: `<hex>  <filename>`."""
    mapping: dict[str, str] = {}
    for raw_line in checksum_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            digest, fname = parts[0].lower(), parts[1].strip().lstrip("*")
            mapping[Path(fname).name] = digest
            mapping[fname] = digest
    return mapping


@dataclass
class LatencyVRAMRecord:
    """Lưu vết độ trễ từng chặng (ms) và bộ nhớ đỉnh GPU (GB) theo Tầng 3 Mục 10.3."""

    t_router_ms: float = 0.0
    t_vqe_ms: float = 0.0
    t_retrieval_ms: float = 0.0
    ttft_ms: float = 0.0
    t_gen_ms: float = 0.0
    t_total_ms: float = 0.0
    peak_vram_gb: float = 0.0
    extra_phases_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class VRAMLatencyTracker:
    """Bộ đếm thời gian từng pha và đo Peak VRAM qua torch.cuda.max_memory_allocated()."""

    def __init__(self) -> None:
        self.record = LatencyVRAMRecord()
        self._start_total: float | None = None

    def start(self) -> None:
        """Khởi động bộ đếm tổng và đặt lại thống kê Peak VRAM."""
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._start_total = time.perf_counter()

    @contextmanager
    def track_phase(self, phase_name: str) -> Iterator[None]:
        """Đo thời gian thực thi (ms) của một pha cụ thể (`router`, `vqe`, `retrieval`, `gen`)."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._assign_phase_time(phase_name, elapsed_ms)

    def stop(self) -> LatencyVRAMRecord:
        """Kết thúc đo tổng thời gian và ghi nhận Peak VRAM (GB)."""
        if self._start_total is not None:
            self.record.t_total_ms = (time.perf_counter() - self._start_total) * 1000.0
        if torch is not None and torch.cuda.is_available():
            peak_bytes = torch.cuda.max_memory_allocated()
            self.record.peak_vram_gb = round(peak_bytes / (1024**3), 4)
        return self.record

    def _assign_phase_time(self, phase_name: str, elapsed_ms: float) -> None:
        key = phase_name.lower()
        rounded = round(elapsed_ms, 3)
        if key == "router":
            self.record.t_router_ms = rounded
        elif key == "vqe":
            self.record.t_vqe_ms = rounded
        elif key == "retrieval":
            self.record.t_retrieval_ms = rounded
        elif key == "ttft":
            self.record.ttft_ms = rounded
        elif key == "gen":
            self.record.t_gen_ms = rounded
        else:
            self.record.extra_phases_ms[phase_name] = rounded
