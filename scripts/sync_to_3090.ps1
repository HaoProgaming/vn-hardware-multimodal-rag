<#
.SYNOPSIS
    Đồng bộ mã nguồn và dữ liệu từ Laptop RTX 3050 lên Máy chủ thuê RTX 3090 qua SSH/SCP.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\sync_to_3090.ps1 -RemoteHost "root@123.45.67.89" -Port 22022 -RemoteDir "/workspace/vn-hardware-multimodal-rag"
#>

param(
    [Parameter(Mandatory=$true)]
    [string]$RemoteHost,
    [int]$Port = 22,
    [string]$RemoteDir = "/workspace/vn-hardware-multimodal-rag",
    [string]$IdentityFile = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$sshOpts = @("-p", "$Port")
$scpOpts = @("-P", "$Port")
if ($IdentityFile) {
    $sshOpts += @("-i", $IdentityFile)
    $scpOpts += @("-i", $IdentityFile)
}

Write-Host "=== [1/3] Tạo thư mục đích trên server $RemoteHost`:$RemoteDir ===" -ForegroundColor Cyan
& ssh @sshOpts $RemoteHost "mkdir -p $RemoteDir"

Write-Host "=== [2/3] Nén mã nguồn, cấu hình, docs và dữ liệu (bỏ qua .venv, __pycache__, .git) ===" -ForegroundColor Cyan
$archivePath = Join-Path $env:TEMP "vn_hardware_rag_sync.tar.gz"
if (Test-Path $archivePath) { Remove-Item $archivePath -Force }

tar -czf $archivePath `
    --exclude=".venv" `
    --exclude=".git" `
    --exclude="__pycache__" `
    --exclude="*.pyc" `
    --exclude="data/qdrant_local" `
    --exclude="models" `
    .agent AGENTS.md configs data docs scripts src experiments `
    requirements-common.txt requirements-local-3050.txt requirements-server-3090.txt README.md

Write-Host "=== [3/3] Tải lên và giải nén trên server RTX 3090 ===" -ForegroundColor Cyan
& scp @scpOpts $archivePath "${RemoteHost}:$RemoteDir/vn_hardware_rag_sync.tar.gz"
& ssh @sshOpts $RemoteHost "cd $RemoteDir && tar -xzf vn_hardware_rag_sync.tar.gz && rm -f vn_hardware_rag_sync.tar.gz && chmod +x scripts/*.sh"

Remove-Item $archivePath -Force
Write-Host "ĐỒNG BỘ THÀNH CÔNG! Chạy lệnh sau trên server RTX 3090 để cài đặt:" -ForegroundColor Green
Write-Host "  cd $RemoteDir && ./scripts/setup_remote_3090.sh" -ForegroundColor Yellow
