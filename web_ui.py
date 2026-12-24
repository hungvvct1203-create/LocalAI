from __future__ import annotations

import argparse
import json
import mimetypes
import queue
import re
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import requests

from config.settings import (
    PROJECT_ROOT,
    get_model_name,
    get_num_ctx,
    get_ollama_base_url,
    verify_ollama_env,
)
from core.guardrails import PermissionGuardrails
from core.orchestrator import MultiAgentOrchestrator
from core.process_lifecycle import ScopedProcessGuard

UI_DIR = PROJECT_ROOT / "ui"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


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


class LocalAIWebApp:
    """Trạng thái ứng dụng Web LocalAI v3.0 (Multi-Conversation + Autonomous Learning + Local RAG)."""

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
        self._chat_lock = threading.Lock()
        self._warming_gpu = False

    def start_background_services(self) -> None:
        """Nạp trước qwen3:14b lên GPU và đồng bộ thư mục workspace/knowledge ở luồng nền."""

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

    def handle_chat(
        self,
        message: str,
        conversation_id: str | None = None,
        deep_think: bool = False,
    ) -> str:
        with self._chat_lock:
            self.bridge.set_status("Đang suy nghĩ...")
            try:
                return self.orchestrator.handle_request(
                    message,
                    conversation_id=conversation_id,
                    deep_think=deep_think,
                )
            finally:
                self.bridge.set_status("")

    def stream_chat_events(
        self,
        message: str,
        conversation_id: str | None = None,
        deep_think: bool = False,
    ):
        q: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def emit(ev: dict[str, Any]) -> None:
            if ev.get("type") in ("status", "tool_start"):
                self.bridge.set_status(str(ev.get("label") or ev.get("text") or "Đang xử lý..."))
            q.put(ev)

        def worker() -> None:
            with self._chat_lock:
                self.bridge.bind_stream_listener(emit)
                self.bridge.set_status("Đang suy nghĩ...")
                try:
                    cid = conversation_id or self.orchestrator.conversations.get_conversation()["id"]
                    reply = self.orchestrator.handle_request(
                        message,
                        on_event=emit,
                        conversation_id=cid,
                        deep_think=deep_think,
                    )
                    updated_conv = self.orchestrator.conversations.get_conversation(cid)
                    q.put(
                        {
                            "type": "done",
                            "reply": reply,
                            "conversation_id": cid,
                            "conversation_title": updated_conv.get("title", ""),
                        }
                    )
                except Exception as exc:
                    q.put({"type": "error", "error": str(exc)})
                finally:
                    self.bridge.bind_stream_listener(None)
                    self.bridge.set_status("")
                    q.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = q.get()
            if item is None:
                break
            yield item

    def save_uploaded_file(self, raw_filename: str, data: bytes) -> dict[str, Any]:
        clean_name = Path(raw_filename).name.strip()
        if not clean_name or clean_name in {".", ".."}:
            raise ValueError("Tên tệp tải lên không hợp lệ.")
        clean_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", clean_name)
        target = self.guardrails.assert_in_sandbox(clean_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        rel = target.relative_to(self.guardrails.sandbox_root).as_posix()
        return {
            "name": target.name,
            "rel_path": rel,
            "size_kb": round(len(data) / 1024, 1),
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
            "sandbox_files": sandbox_files,
            "memory_notes": mem_all["notes"],
            "memory_lessons": mem_all["lessons"],
            "knowledge_docs": kb_docs,
            **self.bridge.get_state(),
        }


def make_handler(app: LocalAIWebApp) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if self.path.startswith(("/api/status", "/api/health", "/api/conversations")):
                return
            super().log_message(fmt, *args)

        def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _serve_static(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Không tìm thấy tệp")
                return
            ctype, _ = mimetypes.guess_type(str(file_path))
            ctype = ctype or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            raw = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if route in ("/", "/index.html"):
                return self._serve_static(UI_DIR / "index.html")
            if route in ("/styles.css", "/app.js"):
                return self._serve_static(UI_DIR / route.lstrip("/"))
            if route in ("/api/health", "/api/status"):
                return self._send_json(app.get_system_snapshot())
            if route == "/api/conversations":
                inc_arch = (qs.get("archived") or ["0"])[0] in {"1", "true"}
                search_q = (qs.get("q") or [""])[0]
                return self._send_json(
                    app.orchestrator.conversations.list_summaries(
                        include_archived=inc_arch,
                        search_query=search_q,
                    )
                )
            if route.startswith("/api/conversations/"):
                cid = urllib.parse.unquote(route[len("/api/conversations/") :]).strip("/")
                if cid.endswith("/export"):
                    real_id = cid[: -len("/export")]
                    md = app.orchestrator.conversations.export_markdown(real_id)
                    return self._send_json({"markdown": md})
                conv = app.orchestrator.conversations.get_conversation(cid)
                return self._send_json({"conversation": conv})
            if route == "/api/history":
                return self._send_json({"history": app.orchestrator.get_history()})
            if route == "/api/memory":
                return self._send_json(app.orchestrator.memory.get_all())
            if route == "/api/knowledge":
                return self._send_json({"documents": app.orchestrator.rag.list_documents()})
            if route.startswith("/api/sandbox/"):
                rel_encoded = route[len("/api/sandbox/") :]
                rel_path = urllib.parse.unquote(rel_encoded)
                try:
                    safe_file = app.guardrails.assert_in_sandbox(rel_path)
                except PermissionError:
                    return self._send_json({"error": "Đường dẫn không hợp lệ"}, status=403)
                if not safe_file.exists() or not safe_file.is_file():
                    return self._send_json({"error": "Không tìm thấy tệp"}, status=404)
                raw = safe_file.read_bytes()
                ctype, _ = mimetypes.guess_type(str(safe_file))
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header(
                    "Content-Disposition",
                    f"inline; filename*=UTF-8''{urllib.parse.quote(safe_file.name)}",
                )
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            length = int(self.headers.get("Content-Length", "0"))

            if route == "/api/upload":
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    return self._send_json({"error": "Kích thước tệp không hợp lệ (tối đa 50 MB)."}, status=400)
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "uploaded_file"))
                file_bytes = self.rfile.read(length)
                try:
                    saved = app.save_uploaded_file(raw_name, file_bytes)
                    return self._send_json({"uploaded": saved})
                except Exception as exc:
                    return self._send_json({"error": str(exc)}, status=400)

            if route == "/api/knowledge/upload":
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    return self._send_json({"error": "Kích thước tệp không hợp lệ (tối đa 50 MB)."}, status=400)
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "knowledge_doc.txt"))
                file_bytes = self.rfile.read(length)
                try:
                    indexed = app.orchestrator.rag.ingest_bytes(raw_name, file_bytes)
                    return self._send_json(
                        {
                            "indexed": indexed,
                            "documents": app.orchestrator.rag.list_documents(),
                        }
                    )
                except Exception as exc:
                    return self._send_json({"error": str(exc)}, status=400)

            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                return self._send_json({"error": "JSON không hợp lệ"}, status=400)

            if route == "/api/chat/stream":
                msg = str(body.get("message") or "").strip()
                cid = body.get("conversation_id")
                deep_think = bool(body.get("deep_think", False))
                if not msg:
                    return self._send_json({"error": "Tin nhắn trống"}, status=400)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for ev in app.stream_chat_events(
                        msg,
                        conversation_id=cid,
                        deep_think=deep_think,
                    ):
                        line = (json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            if route == "/api/chat":
                msg = str(body.get("message") or "").strip()
                cid = body.get("conversation_id")
                deep_think = bool(body.get("deep_think", False))
                if not msg:
                    return self._send_json({"error": "Tin nhắn trống"}, status=400)
                try:
                    reply = app.handle_chat(
                        msg,
                        conversation_id=cid,
                        deep_think=deep_think,
                    )
                    return self._send_json({"reply": reply})
                except Exception as exc:
                    return self._send_json({"error": str(exc)}, status=500)

            if route == "/api/conversations/action":
                action = str(body.get("action") or "")
                cid = str(body.get("id") or "")
                cs = app.orchestrator.conversations
                conv: dict[str, Any] | None = None
                if action == "new":
                    conv = cs.create_conversation()
                elif action == "select":
                    conv = cs.get_conversation(cid)
                elif action == "rename":
                    conv = cs.rename(cid, str(body.get("title") or ""))
                elif action == "pin":
                    conv = cs.toggle_pin(cid)
                elif action == "unread":
                    conv = cs.toggle_unread(cid)
                elif action == "archive":
                    conv = cs.toggle_archive(cid)
                elif action == "fork":
                    idx = body.get("msg_index")
                    conv = cs.fork(cid, int(idx) if idx is not None else None)
                elif action == "split":
                    idx = body.get("msg_index")
                    conv = cs.split(cid, int(idx) if idx is not None else None)
                elif action == "delete":
                    conv = cs.delete(cid)
                else:
                    return self._send_json({"error": f"Hành động không hỗ trợ: {action}"}, status=400)

                inc_arch = bool(body.get("include_archived", False))
                return self._send_json(
                    {
                        "conversation": conv,
                        "summary": cs.list_summaries(include_archived=inc_arch),
                    }
                )

            if route == "/api/approve":
                app_id = str(body.get("id") or "")
                approved = bool(body.get("approved", False))
                ok = app.bridge.resolve(app_id, approved)
                return self._send_json({"resolved": ok, "approved": approved})

            if route == "/api/memory":
                action = str(body.get("action") or "add")
                kind = str(body.get("kind") or "note")
                mem = app.orchestrator.memory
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
                return self._send_json(mem.get_all())

            if route == "/api/knowledge/action":
                action = str(body.get("action") or "")
                if action == "remove":
                    docs = app.orchestrator.rag.remove_document(str(body.get("doc_name") or ""))
                    return self._send_json({"documents": docs})
                if action == "sync":
                    docs = app.orchestrator.rag.sync_folder()
                    return self._send_json({"documents": docs})
                return self._send_json({"documents": app.orchestrator.rag.list_documents()})

            if route == "/api/clear":
                app.orchestrator.clear_history()
                return self._send_json({"cleared": True})

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    return Handler


def run_server(host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True) -> None:
    lifecycle = ScopedProcessGuard(PROJECT_ROOT)
    lifecycle.setup()
    print("[1/2] Đang khởi động và gắn kết Ollama vào phiên CMD này...")
    lifecycle.ensure_ollama_bound()
    print("[OK] Ollama đã sẵn sàng (tắt cửa sổ CMD này sẽ tự tắt toàn bộ chạy ngầm & giải phóng VRAM).")

    app = LocalAIWebApp()
    app.start_background_services()
    server = ThreadingHTTPServer((host, port), make_handler(app))
    url = f"http://{host}:{port}"
    print(f"[2/2] ✦ Giao diện LocalAI v3.0 đang chạy tại: {url}")
    print("      (Đóng cửa sổ CMD này hoặc nhấn Ctrl+C khi bạn dùng xong)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐang tắt máy chủ Web và giải phóng hoàn toàn tiến trình ngầm...")
    finally:
        server.server_close()
        lifecycle.shutdown_all()


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalAI Web UI Server v3.0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
