# Hướng Dẫn Sử Dụng LocalAI trên Ubuntu Linux

Tài liệu hướng dẫn vận hành, cấu hình và kiểm thử hệ thống trợ lý AI cá nhân **LocalAI** chạy cục bộ 100% trên **Ubuntu Linux** (tối ưu cho GPU NVIDIA **RTX 5060 Ti 16GB VRAM** với `qwen3:14b` và `num_ctx=24576`).

---

## 1. Tổng Quan Kiến Trúc

LocalAI vận hành theo kiến trúc **3 lớp** tối ưu tốc độ và an toàn:

1. **Lớp 1 — Gatekeeper & Semantic Router (`core/gatekeeper.py`)**:
   - Tầng 1 dùng **Semantic Router** trên CPU (~15 ms, 0 MB VRAM) để phân luồng nhanh các yêu cầu rõ ràng.
   - Tầng 2 fallback sang LLM Gatekeeper cho yêu cầu phức tạp, chứa URL hoặc nối chuỗi nhiều tổ (`chain`).
2. **Lớp 2 — 4 Agent Chuyên Môn Tinh Gọn (`crews/`)**:
   - **Tổ 1 — SysAdmin (`crew1_sysadmin.py`)**: Khảo sát hệ thống Ubuntu Linux, tìm ứng dụng `.desktop` / Flatpak / Snap / PATH, mở app (`gio launch` / `gtk-launch`) và mở web (`nohup xdg-open ... </dev/null >/dev/null 2>&1 &`) tức thì < 1 giây.
   - **Tổ 2 — Dev (`crew2_dev.py`)**: Viết/sửa mã Python trong `workspace/sandbox/`, hiển thị chữ trực tiếp theo thời gian thực (streaming) và tự chạy `pytest` (0 ms LLM), tự động sửa lỗi tối đa 2 vòng nếu test fail.
   - **Tổ 3 — Research (`crew3_research.py`)**: Tra cứu web, trích xuất phụ đề YouTube/URL/PDF, phân tích CSV/Excel bằng Python và lập báo cáo có trích dẫn nguồn.
   - **Tổ 4 — Study (`crew4_study.py`)**: Đọc tài liệu học tập, soạn ghi chú Markdown và tạo slide PowerPoint `.pptx` 16:9 (không có quyền Terminal).
3. **Lớp 3 — Bộ Khóa An Toàn (`core/guardrails.py` & `config/guardrails_policy.yaml`)**:
   - **Mức Xanh (GREEN)**: Tự động chạy an toàn; mọi script Python Mức Xanh được cô lập cấp nhân Linux bằng **Bubblewrap (`bwrap`)** — tắt mạng ngầm (`--unshare-net`), che kín `/home/<user>` (`--tmpfs /home`), chỉ cho phép ghi trong `workspace/sandbox/`, đồng thời tước sạch biến môi trường chứa API key/token.
   - **Mức Vàng (YELLOW)**: Hiển thị nguyên văn lệnh và yêu cầu bạn bấm **Chạy lệnh** / **Bỏ qua** trên giao diện Web (hoặc nhấn `Enter`/`n` trên CLI). Hỗ trợ duyệt theo lô (Batch Approval) và ngắt ngay khi gặp lỗi.
   - **Mức Đỏ (RED)**: Cấm cứng ở tầng mã nguồn Python (chặn đọc `/etc`, `/boot`, `/root`, `/proc`, `/sys`, `.env`; chặn lệnh phá hủy như `rm -rf /`, `rm -rf ~`, `rm -rf $HOME`, `ufw disable`, `iptables -F`, `mkfs`, `dd`, `chmod -R`).

---

## 2. Khởi Động Nhanh trên Ubuntu

### Khởi động giao diện Web (Khuyên dùng)
```bash
cd /home/hungpc/Data/LocalAI
./start_localai.sh
```
- Trình duyệt sẽ tự động mở tại **http://127.0.0.1:7860**.
- Script tự nạp cấu hình chống tràn VRAM từ `config/ollama.env` (`OLLAMA_NUM_CTX=24576`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`).

### Các chế độ khởi động khác
```bash
# Chỉ kiểm tra môi trường Python venv, thư mục model và Ollama API
./start_localai.sh --check

# Khởi động Web server không tự mở trình duyệt
./start_localai.sh --no-browser

# Chạy trực tiếp ở chế độ dòng lệnh (CLI)
./start_localai.sh --cli
```

---

## 3. Hướng Dẫn Sử Dụng Các Tính Năng Chính

### 3.1. Trò chuyện, Mở App/Web & Công tắc Think
- **Mở ứng dụng trên Ubuntu**: Gõ ví dụ *"Mở Firefox giúp mình"* hoặc *"Mở VS Code"*. AI sẽ tự quét launcher `.desktop` / Flatpak / Snap thật, sau đó xin bạn xác nhận 1 lần trước khi chạy bằng `gio launch` / `gtk-launch`.
- **Mở trang web**: Gõ *"Mở trang chủ YouTube trên trình duyệt"* -> chạy `nohup xdg-open ... </dev/null >/dev/null 2>&1 &`, thoát ngay không treo.
- **Công tắc `Think`**: Bật/tắt chế độ suy luận sâu của `qwen3:14b` ngay trên thanh nhập liệu (an toàn đa luồng, chỉ áp dụng cho lượt gửi hiện tại).
- **Nút `Dừng`**: Ngắt kết nối stream tới Ollama và giải phóng GPU ngay lập tức.

### 3.2. Kho Tri Thức Dài Hạn (Local Hybrid RAG — 0 MB VRAM)
- Bấm **Kho tri thức (RAG)** ở thanh bên trái để nạp file PDF, DOCX, XLSX, CSV, Markdown hoặc mã nguồn vào `workspace/knowledge/`.
- Tài liệu được nhúng vector đa ngôn ngữ bằng CPU (`intfloat/multilingual-e5-small`), không chiếm VRAM GPU, và tự động tra cứu khi bạn hỏi nội dung liên quan.

### 3.3. Kinh Nghiệm Tự Học & Hộp Cát (`workspace/sandbox/`)
- Mở **Kinh nghiệm & Hộp cát** để xem/sửa các quy tắc AI đã tự rút kinh nghiệm khi bạn góp ý, cập nhật hồ sơ cá nhân, hoặc tải trực tiếp các tệp AI tạo ra (`.py`, `.md`, `.pptx`, biểu đồ `.png`) trong `workspace/sandbox/`.
- Kéo-thả trực tiếp tệp vào khung chat để đính kèm nhanh vào cuộc trò chuyện hiện tại.

### 3.4. Phím Tắt Giao Diện Web
- `Enter`: Gửi tin nhắn (`Shift+Enter` để xuống dòng).
- `Ctrl+K`: Tìm kiếm hội thoại ở thanh bên.
- `Alt+Shift+P`: Ghim / Bỏ ghim hội thoại.
- `Ctrl+Alt+A`: Lưu trữ (Archive) hội thoại.

---

## 4. Tối Ưu VRAM 16GB (RTX 5060 Ti)

Cấu hình mặc định trong `config/ollama.env`:
```ini
OLLAMA_FLASH_ATTENTION=1
OLLAMA_KV_CACHE_TYPE=q8_0
OLLAMA_NUM_PARALLEL=1
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_MODELS=/home/hungpc/Data/LocalAI/models
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:14b
OLLAMA_NUM_CTX=24576
```
- Với `qwen3:14b` (Q4_K_M) + `OLLAMA_KV_CACHE_TYPE=q8_0` + `OLLAMA_NUM_CTX=24576`, 100% layer nằm gọn trên VRAM 16GB (~10.5–11.5 GB / 16.3 GB), không tràn sang RAM hệ thống.
- Nếu muốn đồng bộ biến `OLLAMA_NUM_CTX=24576` cho cả lệnh `ollama run` hệ thống (systemd):
  ```bash
  echo 'Environment="OLLAMA_NUM_CTX=24576"' | sudo tee -a /etc/systemd/system/ollama.service.d/override.conf
  sudo systemctl daemon-reload && sudo systemctl restart ollama
  ```

---

## 5. Kiểm Thử Tự Động & Đánh Giá Hiệu Năng Thực Chiến

```bash
cd /home/hungpc/Data/LocalAI

# Chạy toàn bộ bộ kiểm thử tự động (bao gồm kiểm thử cô lập Bubblewrap & Mức Đỏ Linux)
.venv/bin/python -m pytest tests/test_system.py -v

# Chạy benchmark thực chiến 10 tác vụ trên GPU thật và xuất báo cáo logs/eval_report.md
.venv/bin/python tests/eval_real.py

# Kiểm tra trạng thái GPU & layer nạp trên VRAM
nvidia-smi
curl -s http://127.0.0.1:11434/api/ps | python3 -m json.tool
```

---

## 6. Xử Lý Sự Cố Thường Gặp

| Tình huống | Cách kiểm tra & khắc phục |
| :--- | :--- |
| Ollama không phản hồi hoặc báo lỗi quyền đọc model | Chạy `sudo systemctl status ollama` và kiểm tra `/etc/systemd/system/ollama.service.d/override.conf` đã trỏ đúng `OLLAMA_MODELS=/data/LocalAI/models`. |
| Không cài sẵn Bubblewrap (`bwrap`) | Cài nhanh: `sudo apt update && sudo apt install -y bubblewrap`. |
| Mở tệp `.desktop` bị nhảy vào trình soạn thảo | Luôn dùng `gio launch "<file.desktop>"` hoặc `gtk-launch <ten_app>`, không dùng `xdg-open` cho `.desktop`. |
| Muốn hoàn tác code AI vừa sửa trong `workspace/sandbox/` | Chạy `git stash list` trong thư mục dự án con (LocalAI tự động chụp `auto-snapshot` trước khi ghi đè). |
