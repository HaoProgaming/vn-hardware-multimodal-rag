param(
    [int]$Port = 8080,
    [ValidateSet("live_engine", "local_verify")]
    [string]$Mode = "live_engine"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$env:HF_HOME = "E:\hf_cache"
$env:HF_DEACTIVATE_ASYNC_LOAD = "1"
$env:PYTHONUNBUFFERED = "1"

$ruleName = "HardwareRAG-Web-$Port"
$existingRule = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
if (-not $existingRule) {
    Write-Host "[Firewall] Chua co rule '$ruleName' cho cong TCP $Port." -ForegroundColor Yellow
    Write-Host "           Neu dien thoai cung Wi-Fi khong truy cap duoc, mo PowerShell Admin va chay:" -ForegroundColor Yellow
    Write-Host "           New-NetFirewallRule -DisplayName `"$ruleName`" -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow" -ForegroundColor Cyan
} else {
    Write-Host "[Firewall] Da co san rule '$ruleName' cho cong TCP $Port." -ForegroundColor Green
}

$ErrorActionPreference = "Continue"
D:\NLP\.venv\Scripts\python.exe -m src.app.standalone_server --lan --port $Port --mode $Mode --portal all
