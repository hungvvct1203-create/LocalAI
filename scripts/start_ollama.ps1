# Khởi chạy Ollama với 4 biến chống tràn 16GB VRAM + lưu model tại D:\LocalAI\models
$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_MODELS = "D:\LocalAI\models"

$ollamaExe = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
if (-not (Test-Path $ollamaExe)) {
    $ollamaExe = "ollama"
}

Write-Host "Khởi chạy Ollama server với OLLAMA_MODELS=$env:OLLAMA_MODELS ..." -ForegroundColor Cyan
& $ollamaExe serve
