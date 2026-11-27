"""Bộ tách từ tiếng Việt cho BM25, bảo toàn 100% mã hiệu SKU/model phần cứng tiếng Anh."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable


# Regex bắt các mã SKU, tên dòng linh kiện, chuẩn kết nối và kích thước kỹ thuật
HARDWARE_CODE_PATTERN = re.compile(
    r"(?:"
    r"\b[A-Za-z0-9]{1,10}(?:-[A-Za-z0-9.]+){1,6}\b"          # DUAL-RTX4070S-O12G, TUF-GAMING-B760M-PLUS-WIFI-D4, 8-pin, 40-Series
    r"|\b(?:RTX|GTX|RX|ARC|DDR[345]|LGA|AM[45]|PCIe|USB|HDMI|DP|M\.2|NVMe|SATA|ATX)\s*\d+(?:\.\d+)?[A-Za-z0-9]*(?![-\w])"
    r"|\b\d+(?:\.\d+)?\s*(?:VHPWR|W|MHz|GHz|GB|TB|MB|mm|nm)\b"
    r"|\b(?:12VHPWR|80PLUS|80\+|Wi-Fi\s*6E?|Bluetooth\s*\d\.\d|GDDR6X?|HBM\d*)\b"
    r")",
    flags=re.IGNORECASE,
)


def _index_to_alpha_tag(idx: int) -> str:
    """Chuyển chỉ số nguyên sang mã chữ cái thuần túy (VD: XHWAAAX) để VnCoreNLP không tách."""
    chars = []
    n = idx
    for _ in range(4):
        chars.append(chr(ord("A") + (n % 26)))
        n //= 26
    return f"XHW{''.join(reversed(chars))}X"


class HardwareVietnameseTokenizer:
    """Tách từ tiếng Việt dùng py_vncorenlp (nếu khả dụng) và bảo toàn mã hiệu linh kiện."""

    def __init__(
        self,
        vncorenlp_dirs: Iterable[str | Path] = (
            "D:/NLP/vncorenlp_model",
            "./models/vncorenlp",
        ),
        use_vncorenlp: bool = True,
    ) -> None:
        self.vncorenlp_dirs = [Path(d) for d in vncorenlp_dirs]
        self.backend = "regex_fallback"
        self._segmenter = None

        if use_vncorenlp:
            self._init_vncorenlp()

    def _init_vncorenlp(self) -> None:
        """Thử nạp py_vncorenlp từ thư mục local; tự động fallback nếu thiếu Java/JAR."""
        model_dir = next(
            (d for d in self.vncorenlp_dirs if (d / "VnCoreNLP-1.2.jar").is_file()),
            None,
        )
        if model_dir is None:
            return

        original_cwd = os.getcwd()
        try:
            import py_vncorenlp  # type: ignore[import-untyped]

            self._segmenter = py_vncorenlp.VnCoreNLP(
                annotators=["wseg"],
                save_dir=str(model_dir.resolve()),
            )
            self.backend = "py_vncorenlp"
        except Exception:
            self._segmenter = None
            self.backend = "regex_fallback"
        finally:
            if os.getcwd() != original_cwd:
                os.chdir(original_cwd)

    def protect_hardware_tokens(self, text: str) -> tuple[str, dict[str, str]]:
        """Thay thế tạm thời các mã SKU/chuẩn kỹ thuật bằng placeholder chữ cái thuần."""
        replacements: dict[str, str] = {}
        counter = 0

        def _replace(match: re.Match[str]) -> str:
            nonlocal counter
            raw_token = match.group(0).strip()
            normalized = re.sub(r"\s+", "_", raw_token)
            placeholder = _index_to_alpha_tag(counter)
            counter += 1
            replacements[placeholder] = normalized
            return f" {placeholder} "

        masked = HARDWARE_CODE_PATTERN.sub(_replace, text)
        return masked, replacements

    def tokenize(self, text: str) -> list[str]:
        """Tách từ tiếng Việt chuẩn hóa chữ thường nhưng giữ nguyên mã SKU phần cứng."""
        if not text or not text.strip():
            return []

        masked_text, code_map = self.protect_hardware_tokens(text)

        if self._segmenter is not None:
            segmented_sentences = self._segmenter.word_segment(masked_text)
            raw_tokens = " ".join(segmented_sentences).split()
        else:
            raw_tokens = re.findall(r"[\w\-_.]+", masked_text, flags=re.UNICODE)

        restored: list[str] = []
        for tok in raw_tokens:
            clean_tok = tok.strip(".,;:!?()[]{}\"'|-")
            if not clean_tok:
                continue
            if clean_tok in code_map:
                # Giữ nguyên mã SKU chuẩn hóa chữ thường để BM25 bắt chính xác
                restored.append(code_map[clean_tok].lower())
            else:
                restored.append(clean_tok.lower())
        return restored
