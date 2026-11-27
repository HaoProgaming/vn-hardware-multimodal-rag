<#
.SYNOPSIS
    Thiết lập môi trường phát triển trên Laptop Windows (NVIDIA RTX 3050 4GB VRAM).
.DESCRIPTION
    Tạo môi trường ảo .venv (Python 3.11), cài đặt PyTorch CUDA + requirements-local-3050.txt,
    tự động kiểm tra VnCoreNLP tại D:\NLP\vncorenlp_model, và chạy scripts\check_env.py.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\setup_local_3050.ps1
#>

param(
    [switch]$SkipPipInstall,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== [1/5] Kiểm tra GPU & Công cụ hệ thống (Laptop RTX 3050) ===" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if (-not $PythonExe) {
    $candidates = @(
        "C:\Users\CellphoneS 460HG\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\python.exe",
        (Get-Command python -ErrorAction SilentlyContinue).Source,
        (Get-Command py -ErrorAction SilentlyContinue).Source
    )
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) {
            $PythonExe = $c
            break
        }
    }
}

if (-not $PythonExe) {
    throw "Không tìm thấy Python 3.10/3.11. Vui lòng truyền -PythonExe <đường_dẫn_python.exe>."
}
Write-Host "Sử dụng Python: $PythonExe" -ForegroundColor Green

Write-Host "=== [2/5] Cấu hình Cache sang ổ E:\ (tránh đầy ổ C:\) & Tạo .venv ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "E:\.cache\pip", "E:\.cache\huggingface", "E:\.cache\torch", "E:\tmp" | Out-Null
$env:PIP_CACHE_DIR = "E:\.cache\pip"
$env:HF_HOME = "E:\.cache\huggingface"
$env:TORCH_HOME = "E:\.cache\torch"
$env:TMP = "E:\tmp"
$env:TEMP = "E:\tmp"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $PythonExe -m venv .venv
}
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
& $VenvPython --version

if (-not $SkipPipInstall) {
    Write-Host "=== [3/5] Cài đặt PyTorch CUDA 12.4 & Thư viện Local 3050 ===" -ForegroundColor Cyan
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install "torch>=2.4.0" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    & $VenvPython -m pip install -r requirements-local-3050.txt
} else {
    Write-Host "=== [3/5] Bỏ qua pip install theo tham số -SkipPipInstall ===" -ForegroundColor Yellow
}

Write-Host "=== [4/5] Kiểm tra tài nguyên VnCoreNLP & Qdrant Local ===" -ForegroundColor Cyan
if (Test-Path "D:\NLP\vncorenlp_model\VnCoreNLP-1.2.jar") {
    Write-Host "Đã tìm thấy VnCoreNLP tại D:\NLP\vncorenlp_model (không cần tải lại)." -ForegroundColor Green
} else {
    Write-Host "Chưa thấy D:\NLP\vncorenlp_model. Khi chạy WP2.2 hãy chạy py_vncorenlp.download_model(save_dir='./models/vncorenlp')." -ForegroundColor Yellow
}
New-Item -ItemType Directory -Force -Path "data\qdrant_local" | Out-Null

Write-Host "=== [5/5] Chạy kiểm thử chẩn đoán scripts/check_env.py ===" -ForegroundColor Cyan
& $VenvPython scripts\check_env.py
