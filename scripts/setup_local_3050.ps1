<#
.SYNOPSIS
    Thiết lập môi trường phát triển trên Laptop Windows (NVIDIA RTX 3050 4GB VRAM) — 100% trên ổ E:.
.DESCRIPTION
    Tạo môi trường ảo .venv trên ổ E:, gom toàn bộ Cache/Temp/VnCoreNLP/Qdrant về e:\vn-hardware-multimodal-rag\storage,
    cài đặt thư viện, tải sẵn trọng số mô hình và chạy kiểm tra scripts\check_env.py.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\setup_local_3050.ps1
#>

param(
    [switch]$SkipPipInstall,
    [switch]$SkipModelPreload,
    [switch]$IncludeVlmDownload,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== [1/5] Kiểm tra GPU & Công cụ hệ thống (Laptop RTX 3050) ===" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if (-not $PythonExe) {
    $candidates = @(
        (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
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
Write-Host "Sử dụng Python gốc: $PythonExe" -ForegroundColor Green

Write-Host "=== [2/5] Cấu hình Lưu trữ & Cache tập trung vào .\storage trên ổ E: ===" -ForegroundColor Cyan
$StorageRoot = Join-Path $RepoRoot "storage"
New-Item -ItemType Directory -Force -Path `
    "$StorageRoot\pip_cache", `
    "$StorageRoot\hf_cache\hub", `
    "$StorageRoot\torch_cache", `
    "$StorageRoot\tmp", `
    "$StorageRoot\logs", `
    "$RepoRoot\models\vncorenlp", `
    "$RepoRoot\data\qdrant_local" | Out-Null

$env:VN_RAG_STORAGE_ROOT = $StorageRoot
$env:PIP_CACHE_DIR       = "$StorageRoot\pip_cache"
$env:HF_HOME             = "$StorageRoot\hf_cache"
$env:HUGGINGFACE_HUB_CACHE = "$StorageRoot\hf_cache\hub"
$env:TORCH_HOME          = "$StorageRoot\torch_cache"
$env:TMP                 = "$StorageRoot\tmp"
$env:TEMP                = "$StorageRoot\tmp"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $PythonExe -m venv .venv
}
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
& $VenvPython --version

if (-not $SkipPipInstall) {
    Write-Host "=== [3/5] Cài đặt PyTorch CUDA & Thư viện Local 3050 ===" -ForegroundColor Cyan
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install "torch>=2.4.0" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    & $VenvPython -m pip install -r requirements-local-3050.txt
} else {
    Write-Host "=== [3/5] Bỏ qua pip install theo tham số -SkipPipInstall ===" -ForegroundColor Yellow
}

Write-Host "=== [4/5] Kiểm tra VnCoreNLP tại .\models\vncorenlp & Tải sẵn Tài nguyên ===" -ForegroundColor Cyan
if (-not (Test-Path "models\vncorenlp\VnCoreNLP-1.2.jar") -and (Test-Path "D:\NLP\vncorenlp_model\VnCoreNLP-1.2.jar")) {
    & robocopy "D:\NLP\vncorenlp_model" "models\vncorenlp" /E /NFL /NDL /NJH /NJS /NP | Out-Null
    $LASTEXITCODE = 0
}
if (Test-Path "models\vncorenlp\VnCoreNLP-1.2.jar") {
    Write-Host "Đã sẵn sàng VnCoreNLP trên ổ E: (.\models\vncorenlp)." -ForegroundColor Green
} else {
    Write-Host "Chưa thấy .\models\vncorenlp\VnCoreNLP-1.2.jar. Có thể tải bằng py_vncorenlp.download_model(save_dir='./models/vncorenlp')." -ForegroundColor Yellow
}

if (-not $SkipModelPreload) {
    $preArgs = @("scripts\preload_resources.py")
    if ($IncludeVlmDownload) { $preArgs += "--include-vlm" }
    & $VenvPython @preArgs
}

Write-Host "=== [5/5] Chạy kiểm thử chẩn đoán scripts/check_env.py ===" -ForegroundColor Cyan
& $VenvPython scripts\check_env.py
