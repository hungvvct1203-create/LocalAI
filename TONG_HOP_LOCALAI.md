ĐẶC TẢ KỸ THUẬT TỐI ƯU HÓA HỆ THỐNG LOCALAI (v3.0 → v3.5)

Đối tượng thực thi: AI Coding Agent (Antigravity)
Thư mục dự án: D:\LocalAI
Môi trường phần cứng: Intel Core i5-12400F | 32 GB DDR4-3200 | NVIDIA GeForce RTX 5060 Ti (16 GB VRAM) | Windows | Python 3.12.10 (D:\LocalAI\.venv) | Ollama 0.40.25

1. MỤC TIÊU & RÀNG BUỘC CỨNG

Mục tiêu

Tối ưu triệt để tốc độ phản hồi (TTFT & Total Time) và độ chính xác/thông minh của hệ thống LocalAI trên phần cứng RTX 5060 Ti 16 GB VRAM mà vẫn giữ hệ thống ổn định, dễ bảo trì.

Ràng buộc tuyệt đối KHÔNG ĐƯỢC PHÁ VỠ

Giữ nguyên 100% lớp an toàn (Lớp 3): Không được nới lỏng core/guardrails.py và config/guardrails_policy.yaml (Path Traversal Guard, Xanh/Vàng/Đỏ, Env Strip, Auto Git Snapshot, Hard Truncation, UserCancelledError).

Giữ nguyên quản lý tiến trình Win32: Không làm hỏng core/process_lifecycle.py (đóng CMD vẫn phải giải phóng 100% VRAM).

Giữ nguyên 100% chức năng Web UI & Đa hội thoại: Streaming NDJSON, drag-drop tệp, duyệt lệnh 1 chạm, quản lý đa hội thoại (core/conversations.py).

Kiểm thử bắt buộc: Toàn bộ bài kiểm thử trong tests/test_system.py phải tiếp tục PASS 100% sau khi hoàn tất refactor (cập nhật test tương ứng nếu đổi cấu trúc Crew).

2. DANH SÁCH THAY ĐỔI KỸ THUẬT BẮT BUỘC (THỰC THI TUẦN TỰ)

Nhiệm vụ 1: Chuẩn hóa chế độ Thinking & Sampling cho Qwen3

Tệp cần sửa: config/settings.py, web_ui.py, ui/index.html, ui/app.js

Tắt thinking mặc định ở các vai trò không cần thiết:

Đặt thinking=False mặc định cho: gatekeeper, chat, sysadmin (gộp 1A+1B), research (gộp 3A+3B+3C), study (gộp 4A+4B).

Chỉ giữ thinking=True cho dev (khi viết/debug code phức tạp) và cho phép người dùng ghi đè từ giao diện.

Thêm công tắc Suy luận sâu (Think) trên Web UI:

Thêm 1 nút toggle nhỏ cạnh ô nhập liệu trong ui/index.html / ui/app.js (mặc định: Tắt).

Gửi cờ deep_think: bool trong payload POST /api/chat/stream. Khi deep_think=True, orchestrator.py ép thinking=True cho lượt hiện tại.

Áp dụng đúng bộ tham số Sampling khuyến nghị của Qwen3:

Khi thinking=True: temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5.

Khi thinking=False: temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5.

Riêng gatekeeper (ép Pydantic JSON Schema): thinking=False, temperature=0.2, top_p=0.80, top_k=20, presence_penalty=1.0.

Đảm bảo core/llm_client.py truyền đầy đủ temperature, top_p, top_k, presence_penalty (hoặc repeat_penalty tương thích Ollama API) vào payload gửi tới http://127.0.0.1:11434/api/chat.

Nhiệm vụ 2: Sửa triệt để lỗi cắt cụt & nhiễu ngữ cảnh ở Local Hybrid RAG

Tệp cần sửa: core/rag.py, core/orchestrator.py, core/tools.py, requirements.txt

Thay model Embedding (chạy 100% CPU/ONNX, 0 MB VRAM):

Loại bỏ paraphrase-multilingual-MiniLM-L12-v2 (do giới hạn 128 token làm cắt cụt 70–80% chunk 360 từ).

Chuyển sang intfloat/multilingual-e5-small (giới hạn 512 token, hỗ trợ tốt tiếng Việt qua fastembed).

Bắt buộc áp dụng đúng prefix của họ E5: thêm "passage: " vào đầu văn bản khi lập chỉ mục và "query: " vào đầu câu hỏi khi truy vấn.

Lưu model vào D:\LocalAI\models\embeddings.

Nâng cấp thuật toán cắt đoạn (Structure-aware Chunking):

Giảm kích thước chunk mục tiêu xuống 240 từ (chồng lấp 40 từ), đảm bảo nằm gọn dưới ngưỡng 512 token tiếng Việt.

Ưu tiên tách theo ranh giới cấu trúc: tiêu đề Markdown (\n#, \n##, \n###), đoạn trống (\n\n), hoặc ranh giới hàm/class (\ndef , \nclass ) trước khi cắt theo số từ.

Gắn header ngữ cảnh [Tài liệu: <filename>] vào đầu mỗi chunk trước khi nhúng.

Chống bơm nhiễu (Score Threshold & Agentic RAG):

Bổ sung ngưỡng lọc điểm (score threshold) cho kết quả Hybrid RRF; nếu không có chunk nào đạt ngưỡng liên quan thì trả về rỗng [], tuyệt đối không nhét văn bản nhiễu vào prompt.

Bổ sung công cụ search_knowledge(query: str) trong core/tools.py để Agent chủ động tra kho tri thức khi cần, đồng thời chỉ tự động bơm RAG ở orchestrator.py khi độ tương đồng vượt ngưỡng cao.

Tái lập chỉ mục tự động:

Lưu tên model embedding hiện tại vào bảng metadata trong .rag_index.sqlite. Khi phát hiện đổi model embedding, tự động xóa chỉ mục cũ và lập chỉ mục lại toàn bộ workspace/knowledge/.

Nhiệm vụ 3: Tinh gọn 10 vai trò thành 4 Agent đơn (Giảm độ trễ & giữ ngữ cảnh)

Tệp cần sửa: crews/crew1_sysadmin.py, crews/crew2_dev.py, crews/crew3_research.py, crews/crew4_study.py, crews/base.py, core/orchestrator.py, core/gatekeeper.py

Gộp các cặp vai trò nối tiếp gây mất ngữ cảnh & phá KV Cache:

Tổ 1 (SysAdminAgent): Gộp 1A + 1B. Công cụ: find_windows_app, sys_info_readonly, read_file, list_dir, web_search, run_yellow_batch.

Tổ 2 (DevAgent): Gộp 2A + 2B. Công cụ: read_file, list_dir, write_sandbox_file, git_auto_snapshot, run_sandbox_python, web_search.

Chuyển 2C QA Tester thành hàm chạy pytest trực tiếp bằng Python (0ms LLM). Chỉ khi pytest trả về exit_code != 0 mới trả traceback (đã cắt gọn) lại cho DevAgent tự sửa (tối đa 2 vòng).

Tổ 3 (ResearchAgent): Gộp 3A + 3B + 3C. Công cụ: web_search, convert_doc_to_md, read_file, write_sandbox_file, run_sandbox_python. Chỉ ghi workspace/handoff/brief.md khi route == "chain".

Tổ 4 (StudyAgent): Gộp 4A + 4B. Công cụ: read_file, list_dir, convert_doc_to_md, write_sandbox_file, build_slides_from_json, convert_marp_to_slides.

Cập nhật core/gatekeeper.py:

Giữ nguyên bộ sửa lỗi Telex và khóa định tuyến URL bằng Python (trỏ URL về ResearchAgent).

Cập nhật Pydantic schema định tuyến sang 4 Agent mới (sysadmin, dev, research, study) hoặc chat / chain.

Nhiệm vụ 4: Tối ưu KV Cache (Static Prefix) & Observation Masking

Tệp cần sửa: core/llm_client.py, core/orchestrator.py, crews/base.py

Khóa tiền tố tĩnh (Static Prefix Caching):

Trong mọi lượt gọi LLM, đặt phần bất biến (ANTI_HALLUCINATION_RULES, định nghĩa vai trò, quy tắc công cụ) ở đầu system prompt.

Đẩy toàn bộ phần động (ngày giờ Windows hiện tại, kết quả RAG, các bài học user_memory.json) xuống cuối system prompt hoặc gắn vào đầu tin nhắn user gần nhất. Mục tiêu: giúp Ollama tái sử dụng KV Cache giữa các lượt, giảm thời gian prefill.

Observation Masking (Chống phình ngữ cảnh khi gọi nhiều tool):

Trong vòng lặp tool call của core/llm_client.py, giữ nguyên văn nội dung output của 2 bước tool gần nhất.

Với các kết quả tool cũ hơn (từ bước thứ 3 trở về trước trong cùng phiên), tự động nén thành 1 dòng tóm tắt: "[Đã rút gọn kết quả cũ của tool <tool_name>: <200 ký tự đầu>...]". Giữ tổng ngữ cảnh hoạt động hiệu quả dưới 8.000 token.

Nhiệm vụ 5: Semantic Router trên CPU & Đẩy việc nền vào Idle Queue

Tệp cần sửa: core/gatekeeper.py, core/memory.py, core/orchestrator.py

Semantic Router 0 VRAM (~15ms):

Tận dụng chính model intfloat/multilingual-e5-small đang nạp sẵn trên CPU để nhúng các câu mẫu đại diện cho 5 nhóm (chat, sysadmin, dev, research, study).

Khi nhận tin nhắn mới (sau khi sửa Telex và check khóa URL): tính cosine similarity với tập mẫu. Nếu điểm cao nhất >= 0.82 và cách biệt với nhóm nhì >= 0.08 → định tuyến thẳng không cần gọi LLM Gatekeeper (tiết kiệm 1 lượt GPU). Chỉ gọi LLM Gatekeeper khi câu hỏi mơ hồ hoặc có dấu hiệu chain.

Hàng đợi rảnh (Idle Queue) cho tác vụ nền:

Các tác vụ nền như Self-Reflection (core/memory.py) hoặc tự đặt tiêu đề hội thoại không được gọi Ollama song song lúc người dùng đang chat (vì OLLAMA_NUM_PARALLEL=1 sẽ gây nghẽn hàng đợi).

Dùng 1 threading.Lock hoặc queue.Queue kiểm tra trạng thái bận của LLM: chỉ chạy tác vụ nền sau khi luồng trả lời chính đã kết thúc hoàn toàn.

Nhiệm vụ 6: Tận dụng tối đa 16 GB VRAM

Tệp cần sửa: config/ollama.env, scripts/start_ollama.ps1

Kiểm tra lượng VRAM trống thực tế khi chạy qwen3:14b (Q4_K_M, num_ctx=16384, OLLAMA_KV_CACHE_TYPE=q8_0).

Nếu dung lượng ổ D cho phép và tải được bản qwen3:14b-q5_K_M (hoặc qwen3:14b bản quant cao hơn vừa khít ≤ 14.5 GB VRAM kèm KV cache), thực hiện so sánh benchmark với bản Q4_K_M hiện tại bằng tests/eval_real.py ở Nhiệm vụ 7 và giữ lại cấu hình có điểm chất lượng + tốc độ tốt hơn (đảm bảo 100% layer nằm trên GPU, không tràn sang RAM DDR4).

Nhiệm vụ 7: Xây dựng bộ Benchmark thực chiến & Nghiệm thu tự động

Tệp cần tạo mới: tests/eval_real.py

Viết script tests/eval_real.py chạy trực tiếp qua Orchestrator (không mock LLM) với 10 tác vụ chuẩn:

2 câu chat tiếng Việt thông thường (đo TTFT và độ tự nhiên).

2 câu hỏi tra cứu tài liệu trong workspace/knowledge/ (kiểm tra RAG tìm đúng đoạn, không bịa).

2 tác vụ Tổ 2 Dev: viết script Python + tự chạy kiểm thử trong sandbox.

2 tác vụ Tổ 3 Research: tìm kiếm web / tóm tắt nội dung.

2 tác vụ Tổ 1 SysAdmin: kiểm tra thông tin máy / tìm phần mềm Windows (chỉ chạy bước đọc/tìm, không tự bấm duyệt Vàng).

Script tự động xuất báo cáo dạng bảng ra logs/eval_report.md gồm các cột: Task, Route, Thinking, TTFT (s), Total Time (s), Tool Calls, Status (PASS/FAIL).

3. QUY TRÌNH TỰ KIỂM TRA & BÁO CÁO NGHIỆM THU CỦA AI AGENT

Trước khi kết thúc và báo cáo lại cho người dùng, AI Agent bắt buộc phải tự chạy thành công toàn bộ các lệnh sau tại D:\LocalAI:

# 1. Chạy toàn bộ unit test hệ thống (bắt buộc 100% PASSED)
.\.venv\Scripts\python.exe -m pytest tests/test_system.py -v

# 2. Kiểm tra tái lập chỉ mục RAG với model embedding mới
.\.venv\Scripts\python.exe -c "from core.rag import KnowledgeBase; kb = KnowledgeBase(); print(kb.sync())"

# 3. Chạy bộ benchmark thực chiến và xuất báo cáo
.\.venv\Scripts\python.exe tests/eval_real.py


Định dạng báo cáo kết quả trả về cho người dùng:

Tóm tắt các tệp đã sửa/tạo mới.

Kết quả pytest (X/X passed).

Bảng so sánh số liệu đo thực tế từ logs/eval_report.md (TTFT trung bình, Total Time trung bình, mức chiếm VRAM thực tế qua nvidia-smi, và tỷ lệ PASS 10/10 tác vụ).

4. CẬP NHẬT MÁY CHỦ WEB ASYNC (v3.5)

- Chuyển `web_ui.py` từ `ThreadingHTTPServer` sang **FastAPI + Uvicorn** (`requirements.txt`: `fastapi>=0.115.0`, `uvicorn>=0.32.0`, `httpx>=0.27.0`), giữ nguyên toàn bộ endpoint GET/POST, NDJSON `/api/chat/stream`, cờ `deep_think`, `ScopedProcessGuard`, `foreground_session()` / Idle Queue và khởi chạy 1 chạm qua `Chay_LocalAI.bat` / `scripts/launch_all.ps1`.
- Phát hiện client disconnect (`request.is_disconnected()`) và bổ sung nút **Dừng** trên UI (`ui/index.html`, `ui/styles.css`, `ui/app.js` + `POST /api/chat/stop`) để gọi `OllamaClient.request_cancel()` đóng socket stream tới Ollama và hủy chờ duyệt lệnh ngay lập tức (giải phóng GPU tức thì).
- Bổ sung tùy chọn **Cloud Escalation** tắt mặc định (`core/llm_client.py`): chỉ kích hoạt fallback OpenAI-compatible (không tool) khi đặt `LOCALAI_CLOUD_ESCALATION=1` kèm `LOCALAI_CLOUD_API_KEY` (hoặc `OPENAI_API_KEY`). Không ảnh hưởng luồng 100% local mặc định.