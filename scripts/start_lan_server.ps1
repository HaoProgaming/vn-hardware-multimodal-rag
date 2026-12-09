param(
    [int]$Port = 8080,
    [ValidateSet("live_engine", "local_verify")]
    [string]$Mode = "live_engine",
    [ValidateSet("text_llm", "grounded_vlm")]
    [string]$WarmupRole = "text_llm",
    [switch]$SkipPreload,
    [switch]$IncludeVlmDownload
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

# ==============================================================================
# 1. ĐỒNG BỘ TOÀN BỘ CACHE, MÔ HÌNH & FILE TẠM VỀ Ổ E: (TRÁNH ĐẦY Ổ C:)
# ==============================================================================
$StorageRoot = if ($env:VN_RAG_STORAGE_ROOT) { $env:VN_RAG_STORAGE_ROOT } else { Join-Path $RepoRoot "storage" }
$HfCache     = Join-Path $StorageRoot "hf_cache"
$TorchCache  = Join-Path $StorageRoot "torch_cache"
$PipCache    = Join-Path $StorageRoot "pip_cache"
$TmpDir      = Join-Path $StorageRoot "tmp"
$LogsDir     = Join-Path $StorageRoot "logs"

New-Item -ItemType Directory -Force -Path $HfCache, "$HfCache\hub", $TorchCache, $PipCache, $TmpDir, $LogsDir | Out-Null

$env:VN_RAG_STORAGE_ROOT       = $StorageRoot
$env:VN_RAG_GPU_WARMUP_ROLE    = $WarmupRole
$env:HF_HOME                   = $HfCache
$env:HUGGINGFACE_HUB_CACHE     = "$HfCache\hub"
$env:TORCH_HOME                = $TorchCache
$env:SENTENCE_TRANSFORMERS_HOME = "$HfCache\sentence_transformers"
$env:XDG_CACHE_HOME            = $StorageRoot
$env:PIP_CACHE_DIR             = $PipCache
$env:TMP                       = $TmpDir
$env:TEMP                      = $TmpDir
$env:TMPDIR                    = $TmpDir
$env:HF_DEACTIVATE_ASYNC_LOAD  = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:_JAVA_OPTIONS             = "-Xmx192m -Xms64m -XX:+UseSerialGC"
$env:PYTHONUNBUFFERED          = "1"

# Ưu tiên môi trường Python .venv nằm ngay trên ổ E: của dự án
$PythonCandidates = @(
    (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
    "E:\NLP\.venv\Scripts\python.exe",
    "D:\NLP\.venv\Scripts\python.exe"
)
$PythonExe = $null
foreach ($cand in $PythonCandidates) {
    if (Test-Path $cand) {
        $PythonExe = $cand
        break
    }
}
if (-not $PythonExe) {
    throw "Không tìm thấy môi trường Python .venv! Hãy chạy .\scripts\setup_local_3050.ps1 trước."
}
Write-Host "[Storage E:] Python  : $PythonExe" -ForegroundColor Green
Write-Host "[Storage E:] Cache   : $StorageRoot" -ForegroundColor Green

# ==============================================================================
# 2. KIỂM TRA FIREWALL LAN
# ==============================================================================
$ruleName = "HardwareRAG-Web-$Port"
$existingRule = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
if (-not $existingRule) {
    Write-Host "[Firewall] Chua co rule '$ruleName' cho cong TCP $Port." -ForegroundColor Yellow
    Write-Host "           Neu dien thoai cung Wi-Fi khong truy cap duoc, mo PowerShell Admin va chay:" -ForegroundColor Yellow
    Write-Host "           New-NetFirewallRule -DisplayName `"$ruleName`" -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow" -ForegroundColor Cyan
} else {
    Write-Host "[Firewall] Da co san rule '$ruleName' cho cong TCP $Port." -ForegroundColor Green
}

# ==============================================================================
# 3. KIỂM TRA / TẢI SẴN TRỌNG SỐ TRÊN Ổ E: & KHỞI ĐỘNG SERVER (NẠP SẴN 100%)
# ==============================================================================
$ErrorActionPreference = "Continue"
if (-not $SkipPreload) {
    $hasWhisper = Test-Path (Join-Path $RepoRoot "models\phowhisper_small_safetensors\model.safetensors")
    $hasQwen    = Test-Path (Join-Path $HfCache "hub\models--Qwen--Qwen2.5-1.5B-Instruct")
    $hasIndex   = Test-Path (Join-Path $RepoRoot "data\qdrant_local\bm25_index_v1.pkl")
    if ($IncludeVlmDownload -or -not ($hasWhisper -and $hasQwen -and $hasIndex)) {
        $preloadArgs = @("scripts\preload_resources.py")
        if ($IncludeVlmDownload) { $preloadArgs += "--include-vlm" }
        & $PythonExe @preloadArgs
    } else {
        Write-Host "[Storage E:] Da san sang 100% trong so tren dia E: -> Vao thang Startup Preload!" -ForegroundColor Cyan
    }
}

$serverArgs = @("-m", "src.app.standalone_server", "--lan", "--port", "$Port", "--mode", $Mode, "--portal", "all")
if ($SkipPreload) {
    $serverArgs += "--no-preload"
} else {
    $serverArgs += @("--preload", "--warmup-role", $WarmupRole)
}
& $PythonExe @serverArgs
