from __future__ import annotations

import argparse
import asyncio
import json
import logging
import mimetypes
import queue
import re
import threading
import time
import urllib.parse
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Callable

import requests
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from config.settings import (
    PROJECT_ROOT,
    get_model_name,
    get_num_ctx,
    get_ollama_base_url,
    verify_ollama_env,
)
from core.guardrails import PermissionGuardrails, UserCancelledError
from core.llm_client import StreamCancelledError, get_cloud_escalation_status
from core.orchestrator import MultiAgentOrchestrator
from core.process_lifecycle import ScopedProcessGuard
from core.scheduler import BackgroundScheduler

UI_DIR = PROJECT_ROOT / "ui"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
QUIET_ACCESS_PREFIXES = ("/api/status", "/api/health", "/api/conversations")


class _QuietAccessLogFilter(logging.Filter):
    """Ẩn log polling định kỳ (/api/status, /api/health, /api/conversations) để console gọn sạch."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(f"GET {p}" in msg for p in QUIET_ACCESS_PREFIXES)


def _install_access_log_filter() -> None:
    logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _QuietAccessLogFilter) for f in logger.filters):
        logger.addFilter(_QuietAccessLogFilter())


class WebApprovalBridge:
    """Cầu nối xác nhận lệnh Mức Vàng bất đồng bộ (đẩy tức thì qua luồng stream)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, Any] | None = None
        self._event = threading.Event()
        self._decision: bool = False
        self._status_text: str = ""
        self._stream_listener: Callable[[dict[str, Any]], None] | None = None

    def bind_stream_listener(self, listener: Callable[[dict[str, Any]], None] | None) -> None:
        with self._lock:
            self._stream_listener = listener

    def set_status(self, text: str) -> None:
        with self._lock:
            self._status_text = text

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "busy_text": self._status_text,
                "pending_approval": dict(self._pending) if self._pending else None,
            }

    def request_user_approval(self, prompt_text: str) -> bool:
        approval_id = uuid.uuid4().hex[:10]
        lines = [ln.strip() for ln in prompt_text.splitlines() if ln.strip()]
        clean_cmds: list[str] = []
        for ln in lines:
            if ln.startswith("⚡ Sắp chạy trên máy:"):
                clean_cmds.append(ln.replace("⚡ Sắp chạy trên máy:", "").strip())
            elif re.match(r"^\d+\.\s+", ln):
                clean_cmds.append(re.sub(r"^\d+\.\s+", "", ln))
        if not clean_cmds:
            clean_cmds = lines

        pending_obj = {
            "id": approval_id,
            "commands": clean_cmds,
            "created_at": time.time(),
        }
        with self._lock:
            self._event.clear()
            self._decision = False
            self._pending = pending_obj
            self._status_text = "Đang chờ bạn xác nhận chạy lệnh trên máy..."
            listener = self._stream_listener

        if listener is not None:
            listener({"type": "approval_needed", "pending": pending_obj})

        responded = self._event.wait(timeout=300)
        with self._lock:
            approved = bool(responded and self._decision)
            self._pending = None
            self._status_text = "Đang thực thi lệnh..." if approved else ""
        return approved

    def resolve(self, approval_id: str, approved: bool) -> bool:
        with self._lock:
            if not self._pending or self._pending.get("id") != approval_id:
                return False
            self._decision = approved
            self._event.set()
            return True

    def cancel_pending(self) -> bool:
        """Từ chối ngay lập tức yêu cầu xác nhận đang chờ (khi người dùng bấm Dừng / đóng tab)."""
        with self._lock:
            if not self._pending:
                return False
            self._decision = False
            self._event.set()
            return True


class LocalAIWebApp:
    """Trạng thái ứng dụng Web LocalAI v3.5 (FastAPI Async + Cancellation + Multi-Conversation + Local RAG)."""

    def __init__(self) -> None:
        self.bridge = WebApprovalBridge()
        self.guardrails = PermissionGuardrails(
            project_root=PROJECT_ROOT,
            approval_callback=self.bridge.request_user_approval,
        )
        self.orchestrator = MultiAgentOrchestrator(
            guardrails=self.guardrails,
            strict_brief=False,
        )
        self.scheduler = BackgroundScheduler(
            project_root=PROJECT_ROOT,
            llm_client=self.orchestrator.llm,
            conversations=self.orchestrator.conversations,
        )
        self._chat_lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._active_cancel_event: threading.Event | None = None
        self._warming_gpu = False

    def start_background_services(self) -> None:
        """Nạp trước qwen3:14b lên GPU, đồng bộ thư mục workspace/knowledge và bật Trình lập lịch an toàn."""
        try:
            self.scheduler.start(poll_interval_sec=30.0)
        except Exception:
            pass

        def _warm_and_sync() -> None:
            try:
                self.orchestrator.rag.sync_folder()
            except Exception:
                pass

            base_url = get_ollama_base_url()
            try:
                ps = requests.get(f"{base_url}/api/ps", timeout=2)
                if ps.status_code == 200 and (ps.json().get("models") or []):
                    return
                self._warming_gpu = True
                payload: dict[str, Any] = {
                    "model": get_model_name(),
                    "messages": [{"role": "user", "content": "ok"}],
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"num_ctx": get_num_ctx(), "num_predict": 1},
                }
                if "qwen3" in payload["model"].lower():
                    payload["think"] = False
                requests.post(f"{base_url}/api/chat", json=payload, timeout=180)
            except Exception:
                pass
            finally:
                self._warming_gpu = False

        threading.Thread(target=_warm_and_sync, daemon=True).start()

    def shutdown(self) -> None:
        """Dừng gọn Trình lập lịch nền và các tiến trình MCP stdio khi tắt máy chủ."""
        try:
            self.scheduler.stop()
        except Exception:
            pass
        try:
            mcp_bridge = getattr(self.orchestrator.tools, "mcp_bridge", None)
            if mcp_bridge is not None:
                mcp_bridge.close_all()
        except Exception:
            pass

    def _register_cancel_event(self, ev: threading.Event) -> None:
        with self._cancel_lock:
            self._active_cancel_event = ev

    def _clear_cancel_event(self, ev: threading.Event) -> None:
        with self._cancel_lock:
            if self._active_cancel_event is ev:
                self._active_cancel_event = None

    def cancel_active_chat(self, target_ev: threading.Event | None = None) -> bool:
        """Hủy ngay lập tức lượt stream hiện tại tới Ollama (chỉ hủy khi khớp phiên nếu có target_ev)."""
        with self._cancel_lock:
            ev = self._active_cancel_event
            if target_ev is not None and ev is not target_ev:
                return False
        stopped = False
        if ev is not None:
            if not ev.is_set():
                ev.set()
            stopped = True
            llm = getattr(self.orchestrator, "llm", None)
            req_cancel = getattr(llm, "request_cancel", None) if llm is not None else None
            if callable(req_cancel):
                try:
                    req_cancel(target_ev=ev)
                except TypeError:
                    req_cancel()
        if target_ev is None and self.bridge.cancel_pending():
            stopped = True
        elif target_ev is not None and ev is not None and self.bridge.cancel_pending():
            stopped = True
        return stopped

    def handle_chat(
        self,
        message: str,
        conversation_id: str | None = None,
        deep_think: bool | None = None,
    ) -> str:
        cancel_ev = threading.Event()
        with self._chat_lock:
            self._register_cancel_event(cancel_ev)
            self.bridge.set_status("Đang suy nghĩ...")
            try:
                llm = getattr(self.orchestrator, "llm", None)
                ctx = (
                    llm.cancellable_session(cancel_ev)
                    if llm is not None and callable(getattr(llm, "cancellable_session", None))
                    else None
                )
                if ctx is not None:
                    with ctx:
                        return self.orchestrator.handle_request(
                            message,
                            conversation_id=conversation_id,
                            deep_think=deep_think,
                        )
                return self.orchestrator.handle_request(
                    message,
                    conversation_id=conversation_id,
                    deep_think=deep_think,
                )
            finally:
                self._clear_cancel_event(cancel_ev)
                self.bridge.set_status("")

    def _run_chat_worker(
        self,
        message: str,
        conversation_id: str | None,
        deep_think: bool | None,
        cancel_ev: threading.Event,
        emit_fn: Callable[[dict[str, Any] | None], None],
    ) -> None:
        def emit(ev: dict[str, Any]) -> None:
            if cancel_ev.is_set():
                return
            if ev.get("type") in ("status", "tool_start"):
                self.bridge.set_status(str(ev.get("label") or ev.get("text") or "Đang xử lý..."))
            emit_fn(ev)

        with self._chat_lock:
            if cancel_ev.is_set():
                emit_fn({"type": "cancelled", "message": "Đã dừng phản hồi."})
                emit_fn(None)
                return

            self._register_cancel_event(cancel_ev)
            self.bridge.bind_stream_listener(emit)
            self.bridge.set_status("Đang suy nghĩ...")
            try:
                cid = conversation_id or self.orchestrator.conversations.get_conversation()["id"]
                llm = getattr(self.orchestrator, "llm", None)
                ctx = (
                    llm.cancellable_session(cancel_ev)
                    if llm is not None and callable(getattr(llm, "cancellable_session", None))
                    else None
                )
                if ctx is not None:
                    with ctx:
                        reply = self.orchestrator.handle_request(
                            message,
                            on_event=emit,
                            conversation_id=cid,
                            deep_think=deep_think,
                        )
                else:
                    reply = self.orchestrator.handle_request(
                        message,
                        on_event=emit,
                        conversation_id=cid,
                        deep_think=deep_think,
                    )

                if cancel_ev.is_set():
                    emit_fn({"type": "cancelled", "message": "Đã dừng phản hồi."})
                    return

                updated_conv = self.orchestrator.conversations.get_conversation(cid)
                emit_fn(
                    {
                        "type": "done",
                        "reply": reply,
                        "conversation_id": cid,
                        "conversation_title": updated_conv.get("title", ""),
                    }
                )
            except (StreamCancelledError, UserCancelledError):
                emit_fn({"type": "cancelled", "message": "Đã dừng phản hồi."})
            except Exception as exc:
                if cancel_ev.is_set():
                    emit_fn({"type": "cancelled", "message": "Đã dừng phản hồi."})
                else:
                    emit_fn({"type": "error", "error": str(exc)})
            finally:
                self._clear_cancel_event(cancel_ev)
                self.bridge.bind_stream_listener(None)
                self.bridge.set_status("")
                emit_fn(None)

    def stream_chat_events(
        self,
        message: str,
        conversation_id: str | None = None,
        deep_think: bool | None = None,
        cancel_event: threading.Event | None = None,
    ):
        """Generator đồng bộ giữ tương thích với mã gọi Python cũ."""
        q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        cancel_ev = cancel_event or threading.Event()
        threading.Thread(
            target=self._run_chat_worker,
            args=(message, conversation_id, deep_think, cancel_ev, q.put),
            daemon=True,
        ).start()
        while True:
            item = q.get()
            if item is None:
                break
            yield item

    def start_async_stream(
        self,
        message: str,
        conversation_id: str | None,
        deep_think: bool | None,
        loop: asyncio.AbstractEventLoop,
    ) -> tuple[asyncio.Queue[dict[str, Any] | None], threading.Event]:
        """Khởi chạy worker trên thread riêng và bơm event NDJSON về asyncio.Queue."""
        aqueue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        cancel_ev = threading.Event()

        def emit_async(item: dict[str, Any] | None) -> None:
            try:
                loop.call_soon_threadsafe(aqueue.put_nowait, item)
            except RuntimeError:
                # Event loop đã đóng -> hủy ngay worker để giải phóng GPU
                cancel_ev.set()

        threading.Thread(
            target=self._run_chat_worker,
            args=(message, conversation_id, deep_think, cancel_ev, emit_async),
            daemon=True,
        ).start()
        return aqueue, cancel_ev

    def save_uploaded_file(self, raw_filename: str, data: bytes) -> dict[str, Any]:
        clean_name = Path(raw_filename).name.strip()
        if not clean_name or clean_name in {".", ".."}:
            raise ValueError("Tên tệp tải lên không hợp lệ.")
        clean_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", clean_name)
        target = self.guardrails.assert_in_sandbox(clean_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        rel = target.relative_to(self.guardrails.sandbox_root).as_posix()
        is_image = target.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
        return {
            "name": target.name,
            "rel_path": rel,
            "size_kb": round(len(data) / 1024, 1),
            "is_image": is_image,
        }

    def get_system_snapshot(self) -> dict[str, Any]:
        base_url = get_ollama_base_url()
        model_name = get_model_name()
        ollama_online = False
        gpu_summary = "Chưa nạp GPU"

        try:
            r = requests.get(f"{base_url}/api/ps", timeout=1.5)
            if r.status_code == 200:
                ollama_online = True
                models = r.json().get("models") or []
                if models:
                    m = models[0]
                    size_gb = round(float(m.get("size", 0)) / (1024**3), 1)
                    vram_gb = round(float(m.get("size_vram", 0)) / (1024**3), 1)
                    pct = int(round((vram_gb / size_gb) * 100)) if size_gb > 0 else 100
                    gpu_summary = f"{vram_gb} GB VRAM ({pct}% GPU)"
                else:
                    gpu_summary = "Đang nạp lên GPU..." if self._warming_gpu else "Sẵn sàng nạp GPU"
        except Exception:
            ollama_online = False
            gpu_summary = "Mất kết nối Ollama"

        sandbox_files: list[dict[str, Any]] = []
        if self.guardrails.sandbox_root.exists():
            for p in sorted(
                self.guardrails.sandbox_root.rglob("*"),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            ):
                if p.is_file() and p.name != ".gitkeep":
                    rel = p.relative_to(self.guardrails.sandbox_root).as_posix()
                    sandbox_files.append(
                        {
                            "name": p.name,
                            "rel_path": rel,
                            "size_kb": round(p.stat().st_size / 1024, 1),
                        }
                    )
                    if len(sandbox_files) >= 30:
                        break

        mem_all = self.orchestrator.memory.get_all()
        kb_docs = self.orchestrator.rag.list_documents()
        env_checks = verify_ollama_env()
        return {
            "ollama_online": ollama_online,
            "model": model_name,
            "gpu_summary": gpu_summary,
            "vram_optimized": all(ok for _, ok in env_checks.values()),
            "cloud_escalation": get_cloud_escalation_status(),
            "sandbox_files": sandbox_files,
            "memory_notes": mem_all["notes"],
            "memory_lessons": mem_all["lessons"],
            "knowledge_docs": kb_docs,
            **self.bridge.get_state(),
        }


def _serve_static_file(file_path: Path) -> Response:
    if not file_path.exists() or not file_path.is_file():
        return JSONResponse({"error": "Không tìm thấy tệp"}, status_code=404)
    ctype, _ = mimetypes.guess_type(str(file_path))
    ctype = ctype or "application/octet-stream"
    return FileResponse(
        path=file_path,
        media_type=ctype,
        headers={"Cache-Control": "no-cache"},
    )


async def _read_json_body(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    raw_body = await request.body()
    if not raw_body:
        return {}, None
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
        if not isinstance(parsed, dict):
            return None, JSONResponse({"error": "JSON phải là object"}, status_code=400)
        return parsed, None
    except json.JSONDecodeError:
        return None, JSONResponse({"error": "JSON không hợp lệ"}, status_code=400)


def create_app(web_app: LocalAIWebApp | None = None) -> FastAPI:
    """Tạo ứng dụng FastAPI tương thích đầy đủ với toàn bộ endpoint UI hiện tại."""
    state = web_app or LocalAIWebApp()
    api = FastAPI(title="LocalAI Web UI", version="3.5", docs_url=None, redoc_url=None)
    api.state.localai = state

    # --- Static UI ---
    @api.get("/")
    @api.get("/index.html")
    async def serve_index() -> Response:
        return _serve_static_file(UI_DIR / "index.html")

    @api.get("/styles.css")
    async def serve_styles() -> Response:
        return _serve_static_file(UI_DIR / "styles.css")

    @api.get("/app.js")
    async def serve_js() -> Response:
        return _serve_static_file(UI_DIR / "app.js")

    # --- GET Endpoints ---
    @api.get("/api/health")
    @api.get("/api/status")
    async def api_status() -> JSONResponse:
        snapshot = await asyncio.to_thread(state.get_system_snapshot)
        return JSONResponse(snapshot, headers={"Cache-Control": "no-store"})

    @api.get("/api/conversations")
    async def api_conversations(archived: str = "0", q: str = "") -> JSONResponse:
        inc_arch = archived in {"1", "true"}
        data = await asyncio.to_thread(
            state.orchestrator.conversations.list_summaries,
            include_archived=inc_arch,
            search_query=q,
        )
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    @api.get("/api/conversations/{cid}/export")
    async def api_conversation_export(cid: str, format: str = "markdown") -> JSONResponse:
        real_id = urllib.parse.unquote(cid).strip("/")
        fmt = format.lower().strip()
        if fmt == "text":
            text = await asyncio.to_thread(state.orchestrator.conversations.export_text, real_id)
            if not text:
                return JSONResponse({"error": "Không tìm thấy hội thoại"}, status_code=404)
            return JSONResponse(
                {"format": "text", "content": text, "markdown": text},
                headers={"Cache-Control": "no-store"},
            )
        if fmt == "json":
            payload = await asyncio.to_thread(state.orchestrator.conversations.export_json, real_id)
            if payload is None:
                return JSONResponse({"error": "Không tìm thấy hội thoại"}, status_code=404)
            content = json.dumps(payload, ensure_ascii=False, indent=2)
            return JSONResponse(
                {"format": "json", "content": content, "data": payload},
                headers={"Cache-Control": "no-store"},
            )
        md = await asyncio.to_thread(state.orchestrator.conversations.export_markdown, real_id)
        if not md:
            return JSONResponse({"error": "Không tìm thấy hội thoại"}, status_code=404)
        return JSONResponse(
            {"format": "markdown", "content": md, "markdown": md},
            headers={"Cache-Control": "no-store"},
        )

    @api.get("/api/conversations/{cid}")
    async def api_conversation_detail(cid: str) -> JSONResponse:
        real_id = urllib.parse.unquote(cid).strip("/")
        conv = await asyncio.to_thread(state.orchestrator.conversations.get_conversation, real_id)
        return JSONResponse({"conversation": conv}, headers={"Cache-Control": "no-store"})

    @api.get("/api/history")
    async def api_history() -> JSONResponse:
        return JSONResponse({"history": state.orchestrator.get_history()}, headers={"Cache-Control": "no-store"})

    @api.get("/api/memory")
    async def api_memory_get() -> JSONResponse:
        return JSONResponse(state.orchestrator.memory.get_all(), headers={"Cache-Control": "no-store"})

    @api.get("/api/knowledge")
    async def api_knowledge_get() -> JSONResponse:
        docs = await asyncio.to_thread(state.orchestrator.rag.list_documents)
        return JSONResponse({"documents": docs}, headers={"Cache-Control": "no-store"})

    @api.get("/api/sandbox/{rel_path:path}")
    async def api_sandbox_file(rel_path: str) -> Response:
        decoded = urllib.parse.unquote(rel_path)
        try:
            safe_file = state.guardrails.assert_in_sandbox(decoded)
        except PermissionError:
            return JSONResponse({"error": "Đường dẫn không hợp lệ"}, status_code=403)
        if not safe_file.exists() or not safe_file.is_file():
            return JSONResponse({"error": "Không tìm thấy tệp"}, status_code=404)
        ctype, _ = mimetypes.guess_type(str(safe_file))
        return FileResponse(
            path=safe_file,
            media_type=ctype or "application/octet-stream",
            headers={
                "Content-Disposition": f"inline; filename*=UTF-8''{urllib.parse.quote(safe_file.name)}"
            },
        )

    # --- POST Endpoints ---
    @api.post("/api/upload")
    async def api_upload(request: Request) -> JSONResponse:
        raw_bytes = await request.body()
        if not raw_bytes or len(raw_bytes) > MAX_UPLOAD_BYTES:
            return JSONResponse({"error": "Kích thước tệp không hợp lệ (tối đa 50 MB)."}, status_code=400)
        raw_name = urllib.parse.unquote(request.headers.get("X-Filename", "uploaded_file"))
        try:
            saved = await asyncio.to_thread(state.save_uploaded_file, raw_name, raw_bytes)
            return JSONResponse({"uploaded": saved})
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @api.post("/api/knowledge/upload")
    async def api_knowledge_upload(request: Request) -> JSONResponse:
        raw_bytes = await request.body()
        if not raw_bytes or len(raw_bytes) > MAX_UPLOAD_BYTES:
            return JSONResponse({"error": "Kích thước tệp không hợp lệ (tối đa 50 MB)."}, status_code=400)
        raw_name = urllib.parse.unquote(request.headers.get("X-Filename", "knowledge_doc.txt"))
        try:
            indexed = await asyncio.to_thread(state.orchestrator.rag.ingest_bytes, raw_name, raw_bytes)
            docs = await asyncio.to_thread(state.orchestrator.rag.list_documents)
            return JSONResponse({"indexed": indexed, "documents": docs})
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @api.post("/api/chat/stream")
    async def api_chat_stream(request: Request) -> Response:
        body, err = await _read_json_body(request)
        if err is not None:
            return err
        assert body is not None
        msg = str(body.get("message") or "").strip()
        cid = body.get("conversation_id")
        raw_dt = body.get("deep_think")
        deep_think = bool(raw_dt) if raw_dt is not None else None
        if not msg:
            return JSONResponse({"error": "Tin nhắn trống"}, status_code=400)

        loop = asyncio.get_running_loop()
        aqueue, cancel_ev = state.start_async_stream(
            message=msg,
            conversation_id=cid,
            deep_think=deep_think,
            loop=loop,
        )

        async def ndjson_generator():
            finished = False
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_ev.set()
                        state.cancel_active_chat(target_ev=cancel_ev)
                        break
                    try:
                        item = await asyncio.wait_for(aqueue.get(), timeout=0.15)
                    except asyncio.TimeoutError:
                        continue
                    if item is None:
                        finished = True
                        break
                    line = (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
                    yield line
            except (asyncio.CancelledError, GeneratorExit):
                cancel_ev.set()
                state.cancel_active_chat(target_ev=cancel_ev)
                raise
            finally:
                if not finished:
                    cancel_ev.set()
                    state.cancel_active_chat(target_ev=cancel_ev)

        return StreamingResponse(
            ndjson_generator(),
            media_type="application/x-ndjson; charset=utf-8",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    @api.post("/api/chat/stop")
    async def api_chat_stop() -> JSONResponse:
        stopped = await asyncio.to_thread(state.cancel_active_chat)
        return JSONResponse({"stopped": stopped}, headers={"Cache-Control": "no-store"})

    @api.post("/api/chat")
    async def api_chat(request: Request) -> JSONResponse:
        body, err = await _read_json_body(request)
        if err is not None:
            return err
        assert body is not None
        msg = str(body.get("message") or "").strip()
        cid = body.get("conversation_id")
        raw_dt = body.get("deep_think")
        deep_think = bool(raw_dt) if raw_dt is not None else None
        if not msg:
            return JSONResponse({"error": "Tin nhắn trống"}, status_code=400)
        try:
            reply = await asyncio.to_thread(state.handle_chat, msg, cid, deep_think)
            return JSONResponse({"reply": reply})
        except (StreamCancelledError, UserCancelledError):
            return JSONResponse({"cancelled": True, "reply": "Đã dừng phản hồi."}, status_code=499)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    @api.post("/api/conversations/action")
    async def api_conversations_action(request: Request) -> JSONResponse:
        body, err = await _read_json_body(request)
        if err is not None:
            return err
        assert body is not None
        action = str(body.get("action") or "").strip().lower()
        cid = str(body.get("id") or "").strip()
        cs = state.orchestrator.conversations
        conv: dict[str, Any] | None = None
        if action == "new":
            conv = cs.create_conversation()
        elif action == "select":
            conv = cs.get_conversation(cid or None)
        elif action == "rename":
            new_title = str(body.get("title") or "").strip()
            if not new_title:
                return JSONResponse({"error": "Tiêu đề không được để trống"}, status_code=400)
            conv = cs.rename(cid, new_title)
            if conv is None:
                return JSONResponse({"error": "Không tìm thấy hội thoại để đổi tên"}, status_code=404)
        elif action == "pin":
            conv = cs.toggle_pin(cid)
            if conv is None:
                return JSONResponse({"error": "Không tìm thấy hội thoại để ghim"}, status_code=404)
        elif action == "unread":
            conv = cs.toggle_unread(cid)
            if conv is None:
                return JSONResponse({"error": "Không tìm thấy hội thoại để đánh dấu"}, status_code=404)
        elif action == "archive":
            conv = cs.toggle_archive(cid)
            if conv is None:
                return JSONResponse({"error": "Không tìm thấy hội thoại để lưu trữ"}, status_code=404)
        elif action == "fork":
            raw_idx = body.get("msg_index")
            idx: int | None = None
            if raw_idx is not None:
                try:
                    idx = int(raw_idx)
                except (TypeError, ValueError):
                    return JSONResponse({"error": "Chỉ số tin nhắn không hợp lệ"}, status_code=400)
            conv = cs.fork(cid, idx)
            if conv is None:
                return JSONResponse({"error": "Không tìm thấy hội thoại để tách nhánh (Fork)"}, status_code=404)
        elif action == "split":
            raw_idx = body.get("msg_index")
            idx = None
            if raw_idx is not None:
                try:
                    idx = int(raw_idx)
                except (TypeError, ValueError):
                    return JSONResponse({"error": "Chỉ số tin nhắn không hợp lệ"}, status_code=400)
            conv = cs.split(cid, idx)
            if conv is None:
                return JSONResponse({"error": "Không tìm thấy hội thoại để tách (Split)"}, status_code=404)
        elif action == "delete":
            conv = cs.delete(cid)
        else:
            return JSONResponse({"error": f"Hành động không hỗ trợ: {action}"}, status_code=400)

        inc_arch = bool(body.get("include_archived", False))
        search_q = str(body.get("q") or "")
        return JSONResponse(
            {
                "conversation": conv,
                "summary": cs.list_summaries(include_archived=inc_arch, search_query=search_q),
            }
        )

    @api.post("/api/approve")
    async def api_approve(request: Request) -> JSONResponse:
        body, err = await _read_json_body(request)
        if err is not None:
            return err
        assert body is not None
        app_id = str(body.get("id") or "")
        approved = bool(body.get("approved", False))
        ok = state.bridge.resolve(app_id, approved)
        return JSONResponse({"resolved": ok, "approved": approved})

    @api.post("/api/memory")
    async def api_memory_post(request: Request) -> JSONResponse:
        body, err = await _read_json_body(request)
        if err is not None:
            return err
        assert body is not None
        action = str(body.get("action") or "add")
        kind = str(body.get("kind") or "note")
        mem = state.orchestrator.memory
        if action == "add":
            val = str(body.get("text") or body.get("note") or "")
            if kind == "lesson":
                mem.add_lesson(val)
            else:
                mem.add_note(val)
        elif action == "remove":
            idx = int(body.get("index", -1))
            if kind == "lesson":
                mem.remove_lesson(idx)
            else:
                mem.remove_note(idx)
        return JSONResponse(mem.get_all())

    @api.post("/api/knowledge/action")
    async def api_knowledge_action(request: Request) -> JSONResponse:
        body, err = await _read_json_body(request)
        if err is not None:
            return err
        assert body is not None
        action = str(body.get("action") or "")
        if action == "remove":
            docs = await asyncio.to_thread(
                state.orchestrator.rag.remove_document,
                str(body.get("doc_name") or ""),
            )
            return JSONResponse({"documents": docs})
        if action == "sync":
            docs = await asyncio.to_thread(state.orchestrator.rag.sync_folder)
            return JSONResponse({"documents": docs})
        docs = await asyncio.to_thread(state.orchestrator.rag.list_documents)
        return JSONResponse({"documents": docs})

    @api.post("/api/clear")
    async def api_clear() -> JSONResponse:
        state.orchestrator.clear_history()
        return JSONResponse({"cleared": True})

    @api.get("/api/mcp/servers")
    async def api_mcp_servers() -> JSONResponse:
        mcp_bridge = getattr(state.orchestrator.tools, "mcp_bridge", None)
        if mcp_bridge is None:
            return JSONResponse({"server_count": 0, "active_servers": 0, "total_tools": 0, "servers": []})
        return JSONResponse(mcp_bridge.get_status())

    @api.post("/api/mcp/reload")
    async def api_mcp_reload() -> JSONResponse:
        mcp_bridge = getattr(state.orchestrator.tools, "mcp_bridge", None)
        if mcp_bridge is None:
            return JSONResponse({"error": "MCPBridge chưa được khởi tạo"}, status_code=503)
        status = await asyncio.to_thread(mcp_bridge.reload)
        return JSONResponse(status)

    @api.get("/api/schedules")
    async def api_schedules_get() -> JSONResponse:
        return JSONResponse(
            {
                "policy": "GREEN_ONLY_IDLE_QUEUE",
                "jobs": state.scheduler.list_jobs(),
            }
        )

    @api.post("/api/schedules")
    async def api_schedules_post(request: Request) -> JSONResponse:
        body, err = await _read_json_body(request)
        if err is not None:
            return err
        assert body is not None
        action = str(body.get("action") or "").strip().lower()
        sched = state.scheduler
        try:
            if action == "add":
                job = sched.add_job(
                    name=str(body.get("name") or ""),
                    task_type=str(body.get("task_type") or "prompt"),
                    prompt=str(body.get("prompt") or ""),
                    enabled=bool(body.get("enabled", True)),
                    interval_minutes=body.get("interval_minutes"),
                    daily_at=body.get("daily_at"),
                    cron=body.get("cron"),
                )
                return JSONResponse({"job": job, "jobs": sched.list_jobs()})
            if action == "toggle":
                jid = str(body.get("id") or "")
                enabled = body.get("enabled")
                job = sched.toggle_job(jid, enabled=bool(enabled) if enabled is not None else None)
                if job is None:
                    return JSONResponse({"error": "Không tìm thấy tác vụ định kỳ"}, status_code=404)
                return JSONResponse({"job": job, "jobs": sched.list_jobs()})
            if action == "delete":
                jid = str(body.get("id") or "")
                ok = sched.remove_job(jid)
                if not ok:
                    return JSONResponse({"error": "Không tìm thấy tác vụ định kỳ"}, status_code=404)
                return JSONResponse({"deleted": True, "jobs": sched.list_jobs()})
            if action == "run_now":
                jid = str(body.get("id") or "")
                ok = sched.run_job_now(jid)
                if not ok:
                    return JSONResponse({"error": "Không tìm thấy tác vụ định kỳ"}, status_code=404)
                return JSONResponse({"queued": True, "jobs": sched.list_jobs()})
            return JSONResponse({"error": f"Hành động không hỗ trợ: {action}"}, status_code=400)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    return api


def run_server(host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True) -> None:
    lifecycle = ScopedProcessGuard(PROJECT_ROOT)
    lifecycle.setup()
    print("[1/2] Đang khởi động và gắn kết Ollama vào phiên CMD này...")
    lifecycle.ensure_ollama_bound()
    print("[OK] Ollama đã sẵn sàng (tắt cửa sổ CMD này sẽ tự tắt toàn bộ chạy ngầm & giải phóng VRAM).")

    web_app = LocalAIWebApp()
    web_app.start_background_services()
    fastapi_app = create_app(web_app)
    _install_access_log_filter()
    url = f"http://{host}:{port}"
    print(f"[2/2] ✦ Giao diện LocalAI v3.5 (FastAPI Async) đang chạy tại: {url}")
    print("      (Đóng cửa sổ CMD này hoặc nhấn Ctrl+C khi bạn dùng xong)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run(
            fastapi_app,
            host=host,
            port=port,
            log_level="info",
            access_log=True,
        )
    except KeyboardInterrupt:
        print("\nĐang tắt máy chủ Web và giải phóng hoàn toàn tiến trình ngầm...")
    finally:
        web_app.cancel_active_chat()
        web_app.shutdown()
        lifecycle.shutdown_all()


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalAI Web UI Server v3.5 (FastAPI Async)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
