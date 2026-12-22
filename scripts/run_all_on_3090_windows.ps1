<#
.SYNOPSIS
    Chay tu dong toan bo 400 mau live_engine (B0, B1, B2, P va 4 Ablations A1-A4)
    tren may WINDOWS co GPU RTX 3090 24GB (KHONG can Ubuntu / WSL / vLLM).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\run_all_on_3090_windows.ps1
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$LogDir = Join-Path $RepoRoot "experiments\logs_3090_win"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " [1/5] Kiem tra GPU & Moi truong Python (.venv) tren Windows 3090" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

$PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    Write-Host "Chua co .venv -> dang chay scripts\setup_local_3050.ps1 de cai PyTorch CUDA + thu vien..." -ForegroundColor Yellow
    powershell -ExecutionPolicy Bypass -File .\scripts\setup_local_3050.ps1
}

$env:_JAVA_OPTIONS = "-Xmx256m -Xms64m -XX:+UseSerialGC"
$env:HF_DEACTIVATE_ASYNC_LOAD = "1"
$Profile = "windows_rtx3090_24gb"

Write-Host "`n==================================================================" -ForegroundColor Cyan
Write-Host " [2/5] Chay B0 (Qwen2.5-7B-Instruct 4-bit NF4, n=400)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
& $PyExe scripts\run_baselines_b0_b1_b2.py --profile $Profile --mode live_engine --systems b0 2>&1 | Tee-Object "$LogDir\run_b0.log"

Write-Host "`n==================================================================" -ForegroundColor Cyan
Write-Host " [3/5] Chay B1 (Qwen2.5-7B-Instruct + Hybrid RAG, n=400)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
& $PyExe scripts\run_baselines_b0_b1_b2.py --profile $Profile --mode live_engine --systems b1 2>&1 | Tee-Object "$LogDir\run_b1.log"

Write-Host "`n==================================================================" -ForegroundColor Cyan
Write-Host " [4/5] Chay B2 (Qwen2.5-VL-7B-Instruct 4-bit NF4, n=400)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
& $PyExe scripts\run_baselines_b0_b1_b2.py --profile $Profile --mode live_engine --systems b2 2>&1 | Tee-Object "$LogDir\run_b2.log"

Write-Host "`n==================================================================" -ForegroundColor Cyan
Write-Host " [5/5] Chay P (4 Pha day du) & 4 Ablations A1-A4 (n=400)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
& $PyExe scripts\run_proposed_and_ablations.py --profile $Profile --mode live_engine 2>&1 | Tee-Object "$LogDir\run_p_ablations.log"

Write-Host "`nTong hop bieu do & bao cao WP6..." -ForegroundColor Yellow
& $PyExe scripts\run_wp6_audit_and_plots.py 2>&1 | Tee-Object "$LogDir\run_wp6.log"

Write-Host "`nHOAN TAT TOAN BO 400 MAU LIVE_ENGINE TREN WINDOWS RTX 3090!" -ForegroundColor Green
Write-Host "De day ket qua ve GitHub, chay:" -ForegroundColor Yellow
Write-Host "  git add -f experiments/master_benchmark_summary.json experiments/*/metrics_summary.json" -ForegroundColor White
Write-Host "  git commit -m 'Add full 400-sample live_engine results from Windows RTX 3090' ; git push origin main" -ForegroundColor White
