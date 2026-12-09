"""WP5.4 Optional Speech Input (STT) Module & Vietnamese-English Hardware Normalizer.

Implements `vinai/PhoWhisper-small` / `vinai/PhoWhisper-medium` Speech-to-Text
integration alongside a deterministic post-ASR code-switching normalizer that
maps Vietnamese phonetic hardware spellings back to canonical SKUs/terms
(e.g., `rờ tê ích năm không chín mươi` -> `RTX 5090`, `pê xê i e` -> `PCIe`).
"""

from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path
from typing import Any


_PHONETIC_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (r"\brờ\s+tê\s+ích\b", "RTX"),
    (r"\bgờ\s+tê\s+ích\b", "GTX"),
    (r"\brờ\s+ích\b", "RX"),
    (r"\bgê\s+đê\s+đê\s+rờ\s+bảy\b", "GDDR7"),
    (r"\bgê\s+đê\s+đê\s+rờ\s+sáu\b", "GDDR6"),
    (r"\bđê\s+đê\s+rờ\s+năm\b", "DDR5"),
    (r"\bđê\s+đê\s+rờ\s+bốn\b", "DDR4"),
    (r"\bđê\s+đê\s+rờ\b", "DDR"),
    (r"\bpê\s+xê\s+i\s+e\b", "PCIe"),
    (r"\bxê\s+pê\s+u\b", "CPU"),
    (r"\bgê\s+pê\s+u\b", "GPU"),
    (r"\bvê\s+gờ\s+a\b", "VGA"),
    (r"\bvê\s+ram\b", "VRAM"),
    (r"\bbê\s+ram\b", "VRAM"),
    (r"\bri\s*zen\b", "Ryzen"),
    (r"\brizen\b", "Ryzen"),
    (r"\bpê\s+ét\s+u\b", "PSU"),
    (r"\bét\s+ét\s+đê\b", "SSD"),
    (r"\ben\s+vê\s+mờ\s+e\b", "NVMe"),
    (r"\bmên\s+bo\b", "Mainboard"),
    (r"\bai\s+o\s+tê\b", "IoT"),
    (r"\be\s+ét\s+pê\b", "ESP"),
    (r"\bti\s+đi\s+pi\b", "TDP"),
    (r"\boát\b", "W"),
    (r"\bwat\b", "W"),
    (r"\bmi\s+li\s+mét\b", "mm"),
    (r"\bghi\s+ga\s+bai\b", "GB"),
    (r"\bghê\s+bê\b", "GB"),
    (r"\btê\s+bê\b", "TB"),
    (r"\bmê\s+ga\s+héc\b", "MHz"),
    (r"\ba\s+tê\s+ích\b", "ATX"),
    (r"\bét\s+ép\s+ích\b", "SFX"),
    (r"\ba\s+mờ\s+đê\b", "AMD"),
    (r"\bờ\s+x\s+mờ\b", "OC"),
    (r"\bsúp\s+pơ\b", "SUPER"),
    (r"\btai\b(?=\s+(?:bao|dài|nguồn|mấy))", "Ti"),
    (r"\bti\s+ai\b", "Ti"),
    (r"\ba\s+sút\b", "ASUS"),
    (r"\bco\s+xe\b", "Corsair"),
    (r"\bxi\s+a\s+xô\s+níc\b", "Seasonic"),
    (r"\bkinh\s+tơn\b", "Kingston"),
    (r"\bgi\s+ga\s+bai\b", "GB"),
    (r"\bmờ\s+ét\s+i\b", "MSI"),
    (r"\bnăm\s+chấm\s+không\b", "5.0"),
    (r"\bbốn\s+chấm\s+không\b", "4.0"),
    (r"\bba\s+chấm\s+một\b", "3.1"),
    (r"\bsáu\s+nghìn\b", "6000"),
    (r"\bnăm\s+nghìn\s+bảy\s+trăm\b", "5700"),
    (r"\btám\s+trăm\s+năm\s+mươi\b", "850"),
    (r"\bbảy\s+trăm\s+năm\s+mươi\b", "750"),
    (r"\bnăm\s+trăm\s+bảy\s+mươi\s+lăm\b", "575"),
    (r"\btám\s+mươi\b", "80"),
    (r"\bmười\s+sáu\b", "16"),
    (r"\bba\s+hai\b", "32"),
    (r"\bnăm\s+mươi\s+triệu\b", "50 triệu"),
    (r"\bba\s+lăm\s+triệu\b", "35 triệu"),
    (r"\bba\s+mươi\s+lăm\s+triệu\b", "35 triệu"),
    (r"\bba\s+mươi\s+triệu\b", "30 triệu"),
    (r"\bhai\s+lăm\s+triệu\b", "25 triệu"),
    (r"\bhai\s+mươi\s+lăm\s+triệu\b", "25 triệu"),
    (r"\bhai\s+mươi\s+triệu\b", "20 triệu"),
    (r"\bmười\s+lăm\s+triệu\b", "15 triệu"),
    (r"\bmười\s+triệu\b", "10 triệu"),
    (r"\b(?:bêu|biu|buil|buid|biuld|buld)\b", "build"),
    (r"\bgờ\s+pê\s+u\b", "GPU"),
    (r"\bsê\s+pê\s+u\b", "CPU"),
    (r"\bhai\s+ka\b", "2K"),
    (r"\bbốn\s+ka\b", "4K"),
    (r"\bmột\s+nghìn\b", "1000"),
    (r"\bsáu\s+trăm\s+năm\s+mươi\b", "650"),
    (r"\bnăm\s+trăm\s+năm\s+mươi\b", "550"),
    (r"\bnăm\s+không\s+chín\s+mươi\b", "5090"),
    (r"\bnăm\s+không\s+tám\s+mươi\b", "5080"),
    (r"\bnăm\s+không\s+bảy\s+mươi\b", "5070"),
    (r"\bbốn\s+không\s+bảy\s+mươi\b", "4070"),
    (r"\bbốn\s+không\s+sáu\s+mươi\b", "4060"),
    (r"\bba\s+không\s+sáu\s+mươi\b", "3060"),
    (r"\bsáu\s+ích\b", "6X"),
)

_VI_DIGIT_MAP: dict[str, str] = {
    "không": "0",
    "một": "1",
    "mốt": "1",
    "hai": "2",
    "ba": "3",
    "bốn": "4",
    "tư": "4",
    "năm": "5",
    "lăm": "5",
    "sáu": "6",
    "bảy": "7",
    "tám": "8",
    "chín": "9",
}

_SPOKEN_MODEL_NUM_RE = re.compile(
    r"\b(?:RTX|GTX|RX|DDR|GDDR|B|Z|X|A)?\s*"
    r"(không|một|hai|ba|bốn|năm|sáu|bảy|tám|chín)"
    r"(?:\s+(?:mươi|lẻ))?"
    r"\s+(không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín)"
    r"\s+(không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín)"
    r"(?:\s+(?:mươi))?\s*(không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín)?\b",
    re.IGNORECASE,
)


def normalize_hardware_codeswitch(text: str) -> str:
    """Normalizes phonetic Vietnamese ASR transcripts into canonical EN/VN hardware terms."""
    out = unicodedata.normalize("NFC", text).strip()

    for pattern, repl in _PHONETIC_REPLACEMENTS:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)

    # Map spoken 3-4 digit model series sequences (e.g., `năm không chín mươi` -> `5090`)
    def _num_repl(match: re.Match[str]) -> str:
        raw_full = match.group(0)
        prefix_m = re.match(r"^(RTX|GTX|RX|DDR|GDDR|B|Z|X|A)\s*", raw_full, re.IGNORECASE)
        prefix = (prefix_m.group(1).upper() + " ") if prefix_m else ""
        digits = []
        for grp in match.groups():
            if grp:
                d = _VI_DIGIT_MAP.get(grp.lower())
                if d is not None:
                    digits.append(d)
        if len(digits) == 3 and "mươi" in raw_full.lower():
            digits.append("0")
        elif len(digits) == 3:
            return raw_full  # Avoid corrupting short non-model counts unless 4 digits/mươi
        return f"{prefix}{''.join(digits)}"

    out = _SPOKEN_MODEL_NUM_RE.sub(_num_repl, out)
    # Collapse `575 W` -> `575W`, `300 mm` formatting consistently
    out = re.sub(r"(\d)\s+([WVA])\b", r"\1\2", out)
    out = re.sub(r"(\d)\s+(GB|TB|MHz|GHz)\b", r"\1\2", out, flags=re.IGNORECASE)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def compute_wer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Computes word-level Levenshtein edit distance and Word Error Rate (WER)."""
    ref_words = unicodedata.normalize("NFC", reference).lower().split()
    hyp_words = unicodedata.normalize("NFC", hypothesis).lower().split()
    n = len(ref_words)
    m = len(hyp_words)
    if n == 0:
        return {"wer": 0.0 if m == 0 else 1.0, "substitutions": 0, "deletions": 0, "insertions": m, "ref_words": 0}

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost # substitution / match
            )

    edits = dp[n][m]
    return {
        "wer": round(edits / float(n), 4),
        "edits": edits,
        "ref_words": n,
        "hyp_words": m,
    }


class VietnameseHardwareSTT:
    """Wrapper around `vinai/PhoWhisper` + post-ASR hardware term normalizer."""

    def __init__(
        self,
        model_name: str = "vinai/PhoWhisper-small",
        device: str = "cpu",
        local_model_dir: Path | str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        default_local = Path(__file__).resolve().parents[2] / "models" / "phowhisper_small_safetensors"
        self.local_model_dir = Path(local_model_dir) if local_model_dir else default_local
        self._pipe: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    def unload(self) -> None:
        """Releases the CPU Whisper pipeline from RAM when idle or under memory pressure."""
        if self._pipe is not None:
            self._pipe = None
            import gc

            gc.collect()

    def _resolve_model_source(self) -> tuple[str, bool]:
        if (self.local_model_dir / "model.safetensors").is_file():
            return str(self.local_model_dir), True
        return self.model_name, False

    def _ensure_pipeline(self) -> Any:
        if self._pipe is None:
            import torch
            from transformers import (
                AutoFeatureExtractor,
                AutoTokenizer,
                WhisperForConditionalGeneration,
                pipeline,
            )

            src, is_local = self._resolve_model_source()
            if is_local:
                try:
                    model = WhisperForConditionalGeneration.from_pretrained(
                        src,
                        local_files_only=True,
                        dtype=torch.float16,
                        device_map=self.device,
                        low_cpu_mem_usage=True,
                    )
                    pipe_kwargs: dict[str, Any] = {}
                except Exception:
                    model = WhisperForConditionalGeneration.from_pretrained(
                        src,
                        local_files_only=True,
                        dtype=torch.float16,
                        low_cpu_mem_usage=True,
                    )
                    pipe_kwargs = {"device": self.device}
                tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)
                feature_extractor = AutoFeatureExtractor.from_pretrained(src, local_files_only=True)
                self._pipe = pipeline(
                    "automatic-speech-recognition",
                    model=model,
                    tokenizer=tokenizer,
                    feature_extractor=feature_extractor,
                    **pipe_kwargs,
                )
            else:
                self._pipe = pipeline(
                    "automatic-speech-recognition",
                    model=self.model_name,
                    device=self.device,
                )
        return self._pipe

    @staticmethod
    def _load_wav_pcm_16k(audio_path: Path) -> Any | None:
        """Reads uncompressed PCM `.wav` directly via stdlib `wave` + `numpy` (no ffmpeg needed)."""
        import wave
        import numpy as np

        try:
            with wave.open(str(audio_path), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                if n_frames <= 0 or sampwidth not in (1, 2, 4):
                    return None
                raw_bytes = wf.readframes(n_frames)
        except Exception:
            return None

        if sampwidth == 2:
            pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            pcm = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            pcm = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0

        if n_channels > 1:
            pcm = pcm.reshape(-1, n_channels).mean(axis=1)
        if framerate != 16000 and len(pcm) > 1:
            duration = len(pcm) / float(framerate)
            target_len = max(1, int(round(duration * 16000)))
            x_old = np.linspace(0.0, 1.0, num=len(pcm), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
        return {"raw": pcm.astype(np.float32), "sampling_rate": 16000}

    def preload(self) -> dict[str, Any]:
        """Pre-loads `vinai/PhoWhisper` into CPU RAM and runs a 0.1s silent warm-up pass."""
        t0 = time.perf_counter()
        asr = self._ensure_pipeline()
        import numpy as np

        silent_audio = np.zeros(1600, dtype=np.float32)
        asr({"raw": silent_audio, "sampling_rate": 16000})
        src, is_local = self._resolve_model_source()
        return {
            "loaded": True,
            "model_name": self.model_name,
            "source": src if is_local else self.model_name,
            "device": self.device,
            "warmup_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def transcribe_and_normalize(
        self,
        audio_path: Path | str | None = None,
        transcript_override: str | None = None,
    ) -> dict[str, Any]:
        """Transcribes speech audio (or normalizes transcript) and tracks latency."""
        t0 = time.perf_counter()
        if transcript_override is not None:
            raw_text = transcript_override
            backend = "text_normalizer"
        elif audio_path is not None and Path(audio_path).is_file():
            import torch

            asr = self._ensure_pipeline()
            p_aud = Path(audio_path)
            wav_input = self._load_wav_pcm_16k(p_aud) if p_aud.suffix.lower() == ".wav" else None
            with torch.inference_mode():
                out = asr(wav_input if wav_input is not None else str(p_aud))
            raw_text = str(out.get("text", "")).strip()
            backend = self.model_name
        else:
            raw_text = ""
            backend = "unavailable"

        normalized = normalize_hardware_codeswitch(raw_text) if raw_text else ""
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "backend": backend,
            "raw_transcript": raw_text,
            "normalized_text": normalized,
            "latency_ms": latency_ms,
        }
