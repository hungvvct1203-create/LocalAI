# Multi-Agent Local (v1.2)

Hệ thống Multi-Agent cục bộ theo kiến trúc **3 lớp** (1 Cổng Chốt Ý + 4 Tổ Chuyên Môn + Bộ Khóa An Toàn bằng Python), tối ưu cho PC Windows **16GB VRAM** với 1 model giữ nóng duy nhất (`qwen3:14b` hoặc `qwen2.5:14b`, `Q4_K_M`, `num_ctx=16384`).

## Cấu trúc thư mục

- `config/ollama.env`: 4 biến môi trường chống tràn VRAM (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`).
- `config/guardrails_policy.yaml`: Chính sách Mức Xanh / Vàng / Đỏ, ngưỡng cắt cụt log và quy tắc tước biến môi trường nhạy cảm.
- `core/gatekeeper.py`: Lớp 1 — Pydantic Schema (`GatekeeperDecision`), hỏi làm rõ tối đa 3 câu, khung xác nhận Action Brief 4 dòng, hỗ trợ `direct` / `single_crew` / `chain`.
- `core/guardrails.py`: Lớp 3 — Path Traversal Guard (`Path.resolve().is_relative_to()`), Env Strip, Git Auto-Snapshot, Hard Truncation, Batch Approval.
- `core/handoff.py`: Giao tiếp một chiều qua `workspace/handoff/` (`brief.md` < 1.500 từ + tệp dữ liệu thô).
- `core/tools.py`: Kho công cụ phân bổ tối đa 3-4 tool/vai trò, bao gồm `build_slides_from_json` và `convert_marp_to_slides` cho Tổ 4 (không cấp Terminal).
- `crews/`: 4 tổ chuyên môn (`crew1_sysadmin.py`, `crew2_dev.py`, `crew3_research.py`, `crew4_study.py`).
- `workspace/`: `sandbox/`, `handoff/`, `templates/`.
- `logs/`: Log đầy đủ các lệnh Terminal và nhật ký duyệt Mức Vàng (`guardrails_audit.jsonl`).

## Cài đặt & Chạy nhanh

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
python main.py
```
