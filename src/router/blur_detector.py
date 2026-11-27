"""Kiểm tra độ mờ ảnh đầu vào bằng phương sai toán tử Laplacian (chặn lỗi dây chuyền từ ảnh mờ)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


def compute_laplacian_variance(image_path: Path | str) -> float:
    """Tính phương sai Laplacian trên ảnh xám; giá trị càng thấp ảnh càng mờ."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh để kiểm tra độ mờ: {path}")

    if cv2 is not None:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Không thể giải mã tệp ảnh: {path}")
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Fallback thuần NumPy nếu môi trường chưa cài opencv-python-headless
    with Image.open(path) as img:
        gray_arr = np.asarray(img.convert("L"), dtype=np.float64)
    padded = np.pad(gray_arr, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    return float(np.var(lap))


def is_image_blurry(
    image_path: Path | str,
    threshold: float = 80.0,
) -> tuple[bool, float]:
    """Trả về `(is_blurry, blur_score)` dựa trên ngưỡng phương sai Laplacian."""
    score = compute_laplacian_variance(image_path)
    return score < threshold, round(score, 3)
