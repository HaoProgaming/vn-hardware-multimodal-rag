"""Tiền xử lý hình ảnh linh kiện (Mục 7.2): chuẩn hóa RGB, xóa EXIF, kiểm tra độ nét và resize chuẩn Qwen2.5-VL."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageOps

from src.router.blur_detector import is_image_blurry


@dataclass(frozen=True)
class ImagePreprocessResult:
    """Thông tin đầu ra sau khi tiền xử lý ảnh phần cứng."""

    source_path: str
    output_path: str | None
    original_size: tuple[int, int]
    processed_size: tuple[int, int]
    exif_stripped: bool
    color_mode: str
    below_min_resolution: bool
    blur_score: float
    is_blurry: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_qwen25_vl_dimensions(
    width: int,
    height: int,
    max_pixels: int = 401408,
    min_pixels: int = 50176,
    factor: int = 28,
) -> tuple[int, int]:
    """Tính kích thước mới bảo toàn tỷ lệ khung hình và chia hết cho patch stride 28 của Qwen2.5-VL."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Kích thước ảnh không hợp lệ: {width}x{height}")

    def _round_to_factor(val: float) -> int:
        return max(factor, int(round(val / factor)) * factor)

    w_bar = _round_to_factor(width)
    h_bar = _round_to_factor(height)

    if w_bar * h_bar > max_pixels:
        beta = math.sqrt((width * height) / float(max_pixels))
        w_bar = max(factor, int(math.floor(width / beta / factor)) * factor)
        h_bar = max(factor, int(math.floor(height / beta / factor)) * factor)
    elif w_bar * h_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / float(width * height))
        w_bar = max(factor, int(math.ceil(width * beta / factor)) * factor)
        h_bar = max(factor, int(math.ceil(height * beta / factor)) * factor)

    return w_bar, h_bar


def preprocess_hardware_image(
    image_path: Path | str,
    output_path: Path | str | None = None,
    min_size: int = 224,
    max_pixels: int = 401408,
    blur_threshold: float = 80.0,
) -> ImagePreprocessResult:
    """Chuẩn hóa ảnh RGB, xóa sạch EXIF cá nhân, kiểm tra độ phân giải và độ nét Laplacian."""
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {src}")

    blurry, blur_score = is_image_blurry(src, threshold=blur_threshold)

    with Image.open(src) as raw_img:
        orig_w, orig_h = raw_img.size
        # Áp dụng hướng xoay EXIF trước khi xóa metadata
        transposed = ImageOps.exif_transpose(raw_img)
        rgb_img = transposed.convert("RGB")
        below_min_res = min(orig_w, orig_h) < min_size

        new_w, new_h = compute_qwen25_vl_dimensions(
            rgb_img.width,
            rgb_img.height,
            max_pixels=max_pixels,
            min_pixels=min_size * min_size,
            factor=28,
        )
        if (new_w, new_h) != rgb_img.size:
            resized = rgb_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        else:
            resized = rgb_img

        # Tạo bản ảnh sạch hoàn toàn không mang theo EXIF/ICC cá nhân
        clean_img = Image.new("RGB", resized.size)
        clean_img.paste(resized)

        saved_path: str | None = None
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            ext = out.suffix.lower()
            if ext in (".jpg", ".jpeg"):
                clean_img.save(out, format="JPEG", quality=95)
            else:
                clean_img.save(out, format="PNG")
            saved_path = str(out)

    return ImagePreprocessResult(
        source_path=str(src),
        output_path=saved_path,
        original_size=(orig_w, orig_h),
        processed_size=(new_w, new_h),
        exif_stripped=True,
        color_mode="RGB",
        below_min_resolution=below_min_res,
        blur_score=blur_score,
        is_blurry=blurry,
    )
