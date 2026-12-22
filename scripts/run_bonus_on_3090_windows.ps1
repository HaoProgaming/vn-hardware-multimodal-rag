<#
.SYNOPSIS
    Chay bo sung 2 thuc nghiem gia tri cao tren Windows RTX 3090 24GB:
      1) Giam khao doc lap LLM-as-a-Judge (Qwen2.5-14B-Instruct 4-bit NF4, 400 luot mu)
      2) Kiem chung Fine-tune QLoRA (Qwen2.5-7B-Instruct 4-bit + LoRA tren 900 mau SFT)
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\run_bonus_on_3090_windows.ps1
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$LogDir = Join-Path $RepoRoot "experiments\logs_3090_win"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

$env:_JAVA_OPTIONS = "-Xmx256m -Xms64m -XX:+UseSerialGC"
$env:HF_DEACTIVATE_ASYNC_LOAD = "1"

Write-Host "=== [1/3] Kiem tra thu vien peft (can cho QLoRA) ===" -ForegroundColor Cyan
& $PyExe -c "import peft" 2>$null
if ($LASTEXITCODE -ne 0) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv pip install --python $PyExe peft
    } else {
        & $PyExe -m pip install peft
    }
}

Write-Host "`n=== [2/3] Chay Giam khao LLM-as-a-Judge (Qwen2.5-14B-Instruct 4-bit, 400 luot) ===" -ForegroundColor Cyan
& $PyExe scripts\run_llm_judge_3090.py --model Qwen/Qwen2.5-14B-Instruct 2>&1 | Tee-Object "$LogDir\run_llm_judge_14b.log"

Write-Host "`n=== [3/3] Chay Kiem chung QLoRA (Qwen2.5-7B-Instruct + LoRA 900 mau SFT) ===" -ForegroundColor Cyan
& $PyExe scripts\run_qlora_ablation_3090.py 2>&1 | Tee-Object "$LogDir\run_qlora_ablation.log"

Write-Host "`nHOAN TAT CA 2 THUC NGHIEM BO SUNG TREN RTX 3090!" -ForegroundColor Green
Write-Host "Ket qua luu tai:" -ForegroundColor Yellow
Write-Host "  - experiments\WP6_2_human_eval\llm_judge_qwen2_5_14b_instruct_results.json" -ForegroundColor White
Write-Host "  - experiments\qlora_ablation_3090\qlora_comparison_summary.json" -ForegroundColor White
