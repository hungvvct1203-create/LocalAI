param(
    [switch]$CheckOnly,
    [switch]$CliMode,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[Console]::InputEncoding = $Utf8NoBom
[Console]::OutputEncoding = $Utf8NoBom
$OutputEncoding = $Utf8NoBom

$ProjectRoot = "D:\LocalAI"
Set-Location $ProjectRoot

$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_KEEP_ALIVE = "-1"
$env:OLLAMA_MODELS = "D:\LocalAI\models"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

function Test-Endpoint([string]$Url) {
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

$pythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    Write-Host "[LỖI] Không tìm thấy Python venv tại: $pythonExe" -ForegroundColor Red
    exit 1
}

if ($CheckOnly) {
    Write-Host "[CHECK-ONLY] Môi trường Python & cấu hình D:\LocalAI sẵn sàng!" -ForegroundColor Green
    exit 0
}

if (-not $CliMode -and (Test-Endpoint "http://127.0.0.1:7860/api/health")) {
    Write-Host "Giao diện Web LocalAI đang mở sẵn — đang chuyển tới trình duyệt..." -ForegroundColor Green
    if (-not $NoBrowser) {
        Start-Process "http://127.0.0.1:7860"
    }
    exit 0
}

try {
    if ($CliMode) {
        & $pythonExe "$ProjectRoot\main.py"
    } elseif ($NoBrowser) {
        & $pythonExe "$ProjectRoot\web_ui.py" --no-browser
    } else {
        & $pythonExe "$ProjectRoot\web_ui.py"
    }
} finally {
    Get-Process ollama, llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}