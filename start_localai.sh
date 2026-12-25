#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CHECK_ONLY=0
CLI_MODE=0
NO_BROWSER=0

for arg in "$@"; do
    case "$arg" in
        --check|-CheckOnly)
            CHECK_ONLY=1
            ;;
        --cli|-CliMode)
            CLI_MODE=1
            ;;
        --no-browser|-NoBrowser)
            NO_BROWSER=1
            ;;
        -h|--help)
            echo "Cách dùng: ./start_localai.sh [--check] [--cli] [--no-browser]"
            exit 0
            ;;
        *)
            echo "[LỖI] Tham số không hợp lệ: $arg" >&2
            exit 2
            ;;
    esac
done

# Nạp biến môi trường tối ưu 16GB VRAM từ config/ollama.env
if [[ -f "$SCRIPT_DIR/config/ollama.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/config/ollama.env"
    set +a
fi

export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-1}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:--1}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$SCRIPT_DIR/models}"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "[LỖI] Không tìm thấy Python venv tại: $PYTHON_BIN" >&2
    exit 1
fi

OLLAMA_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434}"
OLLAMA_URL="${OLLAMA_URL%/}"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "[CHECK-ONLY] Python venv: $("$PYTHON_BIN" --version)"
    echo "[CHECK-ONLY] OLLAMA_MODELS=$OLLAMA_MODELS"
    if [[ -d "$OLLAMA_MODELS/manifests" ]]; then
        echo "[CHECK-ONLY] Tìm thấy manifest model cục bộ sẵn có."
    else
        echo "[CẢNH BÁO] Không thấy thư mục $OLLAMA_MODELS/manifests" >&2
    fi
    if curl -fsS --max-time 2 "$OLLAMA_URL/api/tags" >/dev/null 2>&1; then
        echo "[CHECK-ONLY] Ollama API ($OLLAMA_URL) đang phản hồi tốt."
    else
        TAGS_ERR="$(curl -sS --max-time 2 "$OLLAMA_URL/api/tags" 2>&1 || true)"
        echo "[CẢNH BÁO] Ollama API ($OLLAMA_URL) chưa sẵn sàng: ${TAGS_ERR:-không phản hồi}" >&2
    fi
    echo "[CHECK-ONLY] Môi trường LocalAI Linux sẵn sàng!"
    exit 0
fi

# Kiểm tra nhanh nếu Ollama đang chạy nhưng gặp lỗi quyền truy cập thư mục model
if TAGS_JSON="$(curl -sS --max-time 2 "$OLLAMA_URL/api/tags" 2>/dev/null)" && [[ "$TAGS_JSON" == *'"error"'* ]]; then
    echo "[CẢNH BÁO] Ollama đang chạy nhưng báo lỗi: $TAGS_JSON" >&2
    echo "           Kiểm tra /etc/systemd/system/ollama.service.d/override.conf và quyền thư mục model." >&2
fi

if [[ "$CLI_MODE" -eq 0 ]] && curl -fsS --max-time 2 "http://127.0.0.1:7860/api/health" >/dev/null 2>&1; then
    echo "Giao diện Web LocalAI đang mở sẵn — đang chuyển tới trình duyệt..."
    if [[ "$NO_BROWSER" -eq 0 ]] && command -v xdg-open >/dev/null 2>&1; then
        xdg-open "http://127.0.0.1:7860" >/dev/null 2>&1 &
    fi
    exit 0
fi

CHILD_PID=""
cleanup() {
    local sig="${1:-TERM}"
    if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -"$sig" "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
}

trap 'cleanup TERM; exit 143' SIGTERM
trap 'cleanup HUP; exit 129' SIGHUP
trap 'cleanup INT; exit 130' SIGINT

if [[ "$CLI_MODE" -eq 1 ]]; then
    "$PYTHON_BIN" "$SCRIPT_DIR/main.py" &
elif [[ "$NO_BROWSER" -eq 1 ]]; then
    "$PYTHON_BIN" "$SCRIPT_DIR/web_ui.py" --no-browser &
else
    "$PYTHON_BIN" "$SCRIPT_DIR/web_ui.py" &
fi

CHILD_PID=$!
wait "$CHILD_PID"
EXIT_CODE=$?
CHILD_PID=""
exit "$EXIT_CODE"
