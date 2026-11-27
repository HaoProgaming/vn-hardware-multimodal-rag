"""Bộ tách từ tiếng Việt cho BM25, kích hoạt py_vncorenlp + OpenJDK local và bảo toàn 100% mã SKU."""

from __future__ import annotations

import glob
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterable


# Regex bắt các mã SKU, tên dòng linh kiện, chuẩn kết nối và kích thước kỹ thuật
HARDWARE_CODE_PATTERN = re.compile(
    r"(?:"
    r"\b[A-Za-z0-9]{1,10}(?:-[A-Za-z0-9.]+){1,6}\b"
    r"|\bArc\s+[AB]\d{3}[A-Za-z0-9]*(?![-\w])"
    r"|\b(?:RTX|GTX|RX|DDR[345]|LPDDR\dX?|LGA|AM[45]|PCIe|USB4?|HDMI|DP|M\.2|NVMe|SATA|ATX|SFX)\s*\d+(?:\.\d+)?[A-Za-z0-9]*(?![-\w])"
    r"|\b(?:CUDIMM|LPCAMM2|sTR5|GDDR[67]X?|12VHPWR|12V-2x6|80PLUS|80\+|HBM\d*|Wi-Fi\s*6E?|Wi-Fi\s*7|Bluetooth\s*\d\.\d)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:VHPWR|W|MHz|GHz|GB|TB|MB|mm|nm|MT/s|TOPS|Gbps)\b"
    r")",
    flags=re.IGNORECASE,
)

# Singleton cache cho instance JVM VnCoreNLP (tránh khởi tạo lại nhiều lần trong cùng tiến trình)
_GLOBAL_VNCORENLP_CACHE: dict[str, Any] = {}


def _ensure_java_env() -> str | None:
    """Tự động dò tìm Java/OpenJDK trên máy (ưu tiên Eclipse JRE nếu chưa có java trên PATH)."""
    existing_java = shutil.which("java")
    if existing_java:
        return existing_java

    env_home = os.environ.get("JAVA_HOME")
    if env_home and (Path(env_home) / "bin" / "java.exe").is_file():
        _prepend_java_paths(Path(env_home))
        return str(Path(env_home) / "bin" / "java.exe")

    search_globs = [
        "E:/eclipse-java-*/eclipse/plugins/org.eclipse.justj.openjdk.hotspot.jre.full.win32.x86_64_*/jre",
        "C:/Program Files/Java/jdk*",
        "C:/Program Files/Java/jre*",
        "C:/Program Files/Eclipse Adoptium/jdk*",
        "C:/Program Files/Eclipse Adoptium/jre*",
        "/usr/lib/jvm/java-*-openjdk*",
        "/usr/lib/jvm/default-java",
    ]
    candidates: list[Path] = []
    for pattern in search_globs:
        for match in sorted(glob.glob(pattern), reverse=True):
            candidates.append(Path(match))

    for jre_dir in candidates:
        java_bin = jre_dir / "bin" / ("java.exe" if os.name == "nt" else "java")
        if java_bin.is_file():
            os.environ["JAVA_HOME"] = str(jre_dir)
            _prepend_java_paths(jre_dir)
            return str(java_bin)
    return None


def _prepend_java_paths(jre_dir: Path) -> None:
    """Bổ sung bin và bin/server vào PATH cho pyjnius/py_vncorenlp."""
    extra_dirs = [str(jre_dir / "bin"), str(jre_dir / "bin" / "server")]
    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    for d in reversed(extra_dirs):
        if Path(d).is_dir() and d not in path_parts:
            path_parts.insert(0, d)
    os.environ["PATH"] = os.pathsep.join(path_parts)


def _index_to_alpha_tag(idx: int) -> str:
    """Chuyển chỉ số nguyên sang mã chữ cái thuần túy (VD: XHWAAAX) để VnCoreNLP không tách."""
    chars = []
    n = idx
    for _ in range(4):
        chars.append(chr(ord("A") + (n % 26)))
        n //= 26
    return f"XHW{''.join(reversed(chars))}X"


_PLACEHOLDER_LOWER_RE = re.compile(r"xhw[a-z]{4}x")


class HardwareVietnameseTokenizer:
    """Tách từ tiếng Việt dùng py_vncorenlp (singleton JVM) và bảo toàn mã hiệu linh kiện."""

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
        self.java_executable: str | None = None
        self._segmenter = None

        if use_vncorenlp:
            self._init_vncorenlp()

    def _init_vncorenlp(self) -> None:
        """Khởi tạo hoặc tái sử dụng singleton VnCoreNLP sau khi bảo đảm JAVA_HOME/PATH."""
        model_dir = next(
            (d for d in self.vncorenlp_dirs if (d / "VnCoreNLP-1.2.jar").is_file()),
            None,
        )
        if model_dir is None:
            return

        resolved_dir = str(model_dir.resolve())
        self.java_executable = _ensure_java_env()
        if resolved_dir in _GLOBAL_VNCORENLP_CACHE:
            self._segmenter = _GLOBAL_VNCORENLP_CACHE[resolved_dir]
            self.backend = "py_vncorenlp"
            return

        if self.java_executable is None:
            return

        original_cwd = os.getcwd()
        try:
            import py_vncorenlp  # type: ignore[import-untyped]

            segmenter = py_vncorenlp.VnCoreNLP(
                annotators=["wseg"],
                save_dir=resolved_dir,
            )
            _GLOBAL_VNCORENLP_CACHE[resolved_dir] = segmenter
            self._segmenter = segmenter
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
            raw_tokens = self._segment_with_vncorenlp(masked_text)
        else:
            raw_tokens = re.findall(r"[\w\-_.]+", masked_text, flags=re.UNICODE)

        return self._restore_and_clean(raw_tokens, code_map)

    def tokenize_batch(self, texts: list[str]) -> list[list[str]]:
        """Tách từ hàng loạt cho danh sách văn bản/chunks."""
        return [self.tokenize(item) for item in texts]

    def _segment_with_vncorenlp(self, masked_text: str) -> list[str]:
        """Tách từng dòng để VnCoreNLP xử lý ổn định bảng Markdown và ký tự kỹ thuật."""
        tokens: list[str] = []
        for line in masked_text.splitlines():
            clean_line = line.replace("—", " ").replace("–", " ").strip()
            if not clean_line:
                continue
            segmented = self._segmenter.word_segment(clean_line)
            for sent in segmented:
                tokens.extend(sent.split())
        return tokens

    @staticmethod
    def _restore_and_clean(
        raw_tokens: list[str], code_map: dict[str, str]
    ) -> list[str]:
        """Khôi phục các mã SKU từ placeholder (kể cả khi VnCoreNLP ghép nối '_') và lọc dấu câu."""
        lower_map = {k.lower(): v.lower() for k, v in code_map.items()}
        restored: list[str] = []

        for tok in raw_tokens:
            clean_tok = tok.strip(".,;:!?()[]{}\"'|-#*~`")
            if not clean_tok:
                continue

            lower_tok = clean_tok.lower()
            if _PLACEHOLDER_LOWER_RE.search(lower_tok):
                # Nếu VnCoreNLP nối placeholder với từ khác bằng '_', tách riêng để bảo toàn mã SKU
                for part in lower_tok.split("_"):
                    replaced = _PLACEHOLDER_LOWER_RE.sub(
                        lambda m: lower_map.get(m.group(0), m.group(0)), part
                    ).strip(".,;:!?()[]{}\"'|-#*~`")
                    if replaced:
                        restored.append(replaced)
            else:
                restored.append(lower_tok)
        return restored
