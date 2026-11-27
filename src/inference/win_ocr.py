"""Persistent Windows WinRT OCR reader for offline RTX 3050 baseline checks.

Uses Windows built-in `Windows.Media.Ocr.OcrEngine` via a single persistent
PowerShell stdin/stdout worker to read text pixels from hardware label PNGs
without touching test ground-truth JSON fields or needing external binaries.
Gracefully returns an empty string on non-Windows hosts.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path


_PS_OCR_WORKER_SCRIPT = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime] | Out-Null

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethod
} | Select-Object -First 1)

function Await([object]$WinRtTask, [Type]$ResultType) {
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait() | Out-Null
    return $netTask.Result
}

$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    $path = $line.Trim()
    if (-not $path) { continue }
    try {
        $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) ([Windows.Storage.StorageFile])
        $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $stream.Dispose()
        $bitmap.Dispose()
        $payload = @{ text = $result.Text; error = $null } | ConvertTo-Json -Compress
        [Console]::Out.WriteLine($payload)
        [Console]::Out.Flush()
    } catch {
        $payload = @{ text = ""; error = $_.Exception.Message } | ConvertTo-Json -Compress
        [Console]::Out.WriteLine($payload)
        [Console]::Out.Flush()
    }
}
"""


class PersistentWinRTOCR:
    """Runs Windows.Media.Ocr over local images via a warm PowerShell worker."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> bool:
        if sys.platform != "win32":
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True

        encoded = base64.b64encode(_PS_OCR_WORKER_SCRIPT.encode("utf-16-le")).decode("ascii")
        self._proc = subprocess.Popen(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-EncodedCommand",
                encoded,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        return True

    def extract_text(self, image_path: Path | str) -> str:
        """Reads visible text from an image file path; returns '' on failure."""
        resolved = Path(image_path).resolve()
        if not resolved.exists() or not self._ensure_started():
            return ""
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        try:
            self._proc.stdin.write(os.fspath(resolved) + "\n")
            self._proc.stdin.flush()
            raw_line = self._proc.stdout.readline()
            if not raw_line:
                return ""
            data = json.loads(raw_line)
            return str(data.get("text") or "")
        except (OSError, ValueError):
            self.close()
            return ""

    def close(self) -> None:
        """Terminates the underlying PowerShell OCR worker."""
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except (OSError, subprocess.SubprocessError):
                self._proc.kill()
            self._proc = None

    def __enter__(self) -> "PersistentWinRTOCR":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
