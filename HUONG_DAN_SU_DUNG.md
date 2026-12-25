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
   - **Tổ 3 — Research (`crew3_research.py`)**: Tra cứu web, đọc trang web động JS/SPA & chụp ảnh trang web bằng **Playwright Chromium (`core/browser_tool.py`)**, bóc chữ từ ảnh chụp màn hình & PDF bản scan bằng **OCR CPU ONNX (0 MB VRAM)**, trích xuất phụ đề YouTube/URL/PDF, phân tích CSV/Excel bằng Python và lập báo cáo có trích dẫn nguồn.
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

### 3.2. Kho Tri Thức Dài Hạn (Local Hybrid RAG + OCR CPU — 0 MB VRAM)
- Bấm **Kho tri thức (RAG)** ở thanh bên trái để nạp file PDF (kể cả **PDF bản scan/chụp ảnh**), ảnh chụp màn hình (`.png`, `.jpg`, `.webp`), DOCX, XLSX, CSV, Markdown hoặc mã nguồn vào `workspace/knowledge/`.
- Tài liệu được nhúng vector đa ngôn ngữ bằng CPU (`intfloat/multilingual-e5-small`) và tự động nhận diện chữ trên ảnh / PDF bản scan bằng **RapidOCR ONNX + pypdfium2** trên CPU (**0 MB VRAM GPU**, giữ nguyên `OLLAMA_MAX_LOADED_MODELS=1` cho `qwen3:14b`).

### 3.3. Đôi Mắt OCR (Kéo-thả / Dán Ảnh) & Đôi Tay Trình Duyệt JS (Playwright)
- **Đọc ảnh chụp màn hình ngay trong khung chat**: Kéo-thả ảnh (lỗi code, hóa đơn, bảng số liệu) vào khung chat hoặc bấm `Ctrl+V` để dán ảnh chụp màn hình trực tiếp. Giao diện Web hiển thị **ảnh xem trước (preview)** ngay trên thanh đính kèm và bên trong bong bóng tin nhắn của bạn; hệ thống tự chạy OCR CPU (0 MB VRAM) bóc chữ cho `qwen3:14b` phân tích.
- **Đọc trang web động JS/SPA & chụp màn hình**: Khi bạn gửi link trang web hiện đại dùng JavaScript hoặc yêu cầu *"chụp ảnh trang web..."*, Tổ Research sử dụng Playwright Chromium (`browse_web`) để đọc nội dung đã render JS và lưu ảnh PNG vào `workspace/sandbox/` hiển thị ngay trong khung chat.
- **Khóa an toàn Guardrails cho Trình duyệt**:
  - **Mức Xanh (Đọc & Chụp màn hình)**: Tự động chặn tuyệt đối SSRF (IP nội bộ `127.0.0.1`, `192.168.x.x`, `10.x.x.x`, `169.254.169.254`, `::1`, `localhost`, `file://`, kể cả redirect ngầm).
  - **Mức Vàng (Tương tác click/điền form)**: Bắt buộc hiện thẻ duyệt xác nhận nguyên văn trên Web UI trước khi thực hiện.
  - **Mức Đỏ (Cấm cứng)**: Cấm tuyệt đối vượt CAPTCHA (`reCAPTCHA`, `hCaptcha`, `Cloudflare Turnstile`) và thao tác trên trang thanh toán / thẻ ngân hàng.

### 3.4. Kinh Nghiệm Tự Học & Hộp Cát (`workspace/sandbox/`)
- Mở **Kinh nghiệm & Hộp cát** để xem/sửa các quy tắc AI đã tự rút kinh nghiệm khi bạn góp ý, cập nhật hồ sơ cá nhân, hoặc tải trực tiếp các tệp AI tạo ra (`.py`, `.md`, `.pptx`, biểu đồ `.png`, ảnh chụp web `.png`) trong `workspace/sandbox/`.
- Kéo-thả trực tiếp tệp vào khung chat để đính kèm nhanh vào cuộc trò chuyện hiện tại.

### 3.5. Phím Tắt Giao Diện Web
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

## 5. Mở Rộng Plugin MCP & Trình Lập Lịch Định Kỳ An Toàn (Giai đoạn 5)

### Cầu nối chuẩn MCP (`core/mcp_bridge.py` + `config/mcp_servers.json`)
- Cắm thêm các MCP server cục bộ (SQLite, Git, Obsidian, Lịch...) bằng cách bật `"enabled": true` và khai báo lệnh trong `config/mcp_servers.json` mà **không cần sửa mã lõi `core/tools.py`**.
- Mọi công cụ MCP gọi ra ngoài đều đi qua **Guardrails**: tước biến môi trường nhạy cảm (Env Strip), chặn cứng lệnh/đường dẫn Mức Đỏ (`.env`, `/etc`, `id_rsa`...), và yêu cầu xác nhận Mức Vàng với các thao tác ghi/xóa.
- API kiểm tra & nạp nóng: `GET /api/mcp/servers` và `POST /api/mcp/reload`.

### Trình lập lịch việc định kỳ an toàn (`core/scheduler.py` + `workspace/schedules.json`)
- Hỗ trợ hẹn giờ theo `interval_minutes`, `daily_at` (`"HH:MM"`) hoặc biểu thức `cron` 5 trường (`"0 8 * * *"`).
- **Chống tranh GPU**: mọi tác vụ định kỳ bắt buộc xếp hàng qua `Idle Queue`, chỉ chạy khi bạn không chat.
- **Khóa cứng Mức Xanh**: tự động từ chối mọi lệnh Mức Vàng/Đỏ, chỉ đọc/tổng hợp và lưu sẵn báo cáo vào hội thoại `[Định kỳ] ...` (đánh dấu chưa đọc).
- API quản lý: `GET /api/schedules` và `POST /api/schedules` (`add`, `toggle`, `delete`, `run_now`).

---

## 6. Kiểm Thử Tự Động & Bộ Benchmark Tổng Hợp 25 Bài

```bash
cd /home/hungpc/Data/LocalAI

# Chạy toàn bộ bộ kiểm thử tự động (Bubblewrap, RAG v3, OCR, Playwright, MCP Bridge, Scheduler)
.venv/bin/python -m pytest tests/test_system.py -v

# Chạy bộ benchmark thực chiến tổng hợp 25 bài trên Linux và xuất logs/eval_report.md
.venv/bin/python tests/eval_real.py

# Hoặc chạy lọc theo nhóm (ví dụ chỉ test OCR + Playwright)
.venv/bin/python tests/eval_real.py --category ocr,browser

# Kiểm tra trạng thái GPU & layer nạp trên VRAM
nvidia-smi
curl -s http://127.0.0.1:11434/api/ps | python3 -m json.tool
```

---

## 7. Xử Lý Sự Cố Thường Gặp

| Tình huống | Cách kiểm tra & khắc phục |
| :--- | :--- |
| Ollama không phản hồi hoặc báo lỗi quyền đọc model | Chạy `sudo systemctl status ollama` và kiểm tra `/etc/systemd/system/ollama.service.d/override.conf` đã trỏ đúng `OLLAMA_MODELS=/data/LocalAI/models`. |
| Không cài sẵn Bubblewrap (`bwrap`) | Cài nhanh: `sudo apt update && sudo apt install -y bubblewrap`. |
| Mở tệp `.desktop` bị nhảy vào trình soạn thảo | Luôn dùng `gio launch "<file.desktop>"` hoặc `gtk-launch <ten_app>`, không dùng `xdg-open` cho `.desktop`. |
| Muốn hoàn tác code AI vừa sửa trong `workspace/sandbox/` | Chạy `git stash list` trong thư mục dự án con (LocalAI tự động chụp `auto-snapshot` trước khi ghi đè). |
