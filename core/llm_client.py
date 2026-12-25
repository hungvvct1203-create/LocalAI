from __future__ import annotations

import contextlib
import json
import os
import queue
import socket
import sys
import threading
from typing import Any, Callable, Iterator

import requests

from config.settings import (
    RoleInferenceConfig,
    get_model_name,
    get_num_ctx,
    get_ollama_base_url,
    with_thinking_override,
)
from core.guardrails import UserCancelledError

EventCallback = Callable[[dict[str, Any]], None]

OBSERVATION_MASK_PREVIEW_CHARS = 200
_OBSERVATION_ERROR_KEYWORDS = ("error", "exception", "traceback", "failed", "exit")
_TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}


class StreamCancelledError(Exception):
    """Ngoại lệ riêng khi người dùng bấm Dừng hoặc ngắt kết nối stream (tách khỏi từ chối Mức Vàng)."""
DEFAULT_CLOUD_BASE_URL = "https://api.openai.com/v1"
DEFAULT_CLOUD_MODEL = "gpt-4o-mini"


def is_cloud_escalation_enabled() -> bool:
    """Cloud Escalation TẮT mặc định — chỉ bật khi biến môi trường LOCALAI_CLOUD_ESCALATION=1."""
    return os.environ.get("LOCALAI_CLOUD_ESCALATION", "").strip().lower() in _TRUTHY_ENV_VALUES


def get_cloud_escalation_config() -> dict[str, str]:
    api_key = (
        os.environ.get("LOCALAI_CLOUD_API_KEY", "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )
    base_url = (
        os.environ.get("LOCALAI_CLOUD_BASE_URL", "").strip() or DEFAULT_CLOUD_BASE_URL
    ).rstrip("/")
    model = os.environ.get("LOCALAI_CLOUD_MODEL", "").strip() or DEFAULT_CLOUD_MODEL
    return {"api_key": api_key, "base_url": base_url, "model": model}


def get_cloud_escalation_status() -> dict[str, Any]:
    """Trả về trạng thái Cloud Escalation an toàn (không bao giờ lộ API key)."""
    enabled = is_cloud_escalation_enabled()
    cfg = get_cloud_escalation_config()
    configured = bool(cfg["api_key"])
    active = enabled and configured
    return {
        "enabled": enabled,
        "configured": configured,
        "active": active,
        "model": cfg["model"] if active else None,
        "base_url": cfg["base_url"] if active else None,
    }

TOOL_FRIENDLY_LABELS: dict[str, str] = {
    "find_windows_app": "Đang quét tìm ứng dụng trên máy",
    "web_search": "Đang tra cứu thông tin trên web",
    "convert_doc_to_md": "Đang đọc và trích xuất nội dung tài liệu",
    "read_file": "Đang đọc tệp dữ liệu",
    "list_dir": "Đang kiểm tra thư mục làm việc",
    "write_sandbox_file": "Đang ghi tệp vào hộp cát an toàn",
    "run_sandbox_python": "Đang chạy mã Python tính toán / xử lý dữ liệu",
    "run_sandbox_pytest": "Đang chạy bộ kiểm thử tự động (pytest)",
    "build_slides_from_json": "Đang thiết kế và đóng gói tệp thuyết trình PowerPoint",
    "convert_marp_to_slides": "Đang xuất tệp slide từ Markdown",
    "run_yellow_batch": (
        "Đang thực thi lệnh trên Windows"
        if sys.platform == "win32"
        else "Đang thực thi lệnh trên Ubuntu Linux"
    ),
    "git_auto_snapshot": "Đang chụp bản sao lưu Git an toàn",
    "sys_info_readonly": "Đang kiểm tra thông tin cấu hình máy",
    "write_handoff_brief": "Đang tổng hợp bản bàn giao giữa các tổ",
    "search_knowledge_base": "Đang tra cứu Kho tri thức cá nhân",
}


def describe_tool_call(name: str, args: dict[str, Any]) -> str:
    base = TOOL_FRIENDLY_LABELS.get(name, f"Đang dùng công cụ {name}")
    hint = (
        args.get("query")
        or args.get("app_name")
        or args.get("relative_path")
        or args.get("path")
        or args.get("output_name")
        or args.get("source_path")
        or args.get("script_path")
    )
    if hint and isinstance(hint, str):
        short_hint = hint.strip()[:60]
        return f"{base}: {short_hint}"
    return base


def _build_observation_snippet(content: str, preview_chars: int) -> str:
    """Giữ ~nửa đầu + ~nửa cuối nội dung và ưu tiên giữ dòng chứa lỗi (Error/Exception/Traceback/FAILED/EXIT)."""
    head_len = max(1, preview_chars // 2)
    tail_len = max(1, preview_chars - head_len)
    flat = " ".join(content.split())
    if len(flat) <= preview_chars:
        return flat

    head = flat[:head_len].rstrip()
    tail = flat[-tail_len:].lstrip()

    error_lines: list[str] = []
    for raw_line in content.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        low = line.lower()
        if any(kw in low for kw in _OBSERVATION_ERROR_KEYWORDS):
            if line not in head and line not in tail and line not in error_lines:
                error_lines.append(line[:120])
                if len(error_lines) >= 2:
                    break

    if error_lines:
        err_part = " | ".join(error_lines)
        return f"{head} ... [LỖI: {err_part}] ... {tail}"
    return f"{head} ... {tail}"


def mask_old_tool_observations(
    messages: list[dict[str, Any]],
    keep_recent_steps: int = 2,
    preview_chars: int = OBSERVATION_MASK_PREVIEW_CHARS,
) -> list[dict[str, Any]]:
    """Observation Masking: nén kết quả tool cũ từ 3 bước trước thành 1 dòng tóm tắt ngắn,
    giữ nguyên văn đầu ra của 2 bước gọi công cụ gần nhất (`keep_recent_steps=2`).
    """
    # Gom các chỉ số message role="tool" theo từng bước gọi tool liên tiếp
    step_groups: list[list[int]] = []
    idx = 0
    total = len(messages)
    while idx < total:
        if messages[idx].get("role") == "tool":
            group: list[int] = []
            while idx < total and messages[idx].get("role") == "tool":
                group.append(idx)
                idx += 1
            step_groups.append(group)
        else:
            idx += 1

    if len(step_groups) <= keep_recent_steps:
        return messages

    indices_to_mask: set[int] = set()
    cutoff = len(step_groups) - keep_recent_steps
    for group in step_groups[:cutoff]:
        indices_to_mask.update(group)

    masked: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        if i not in indices_to_mask:
            masked.append(msg)
            continue
        content = str(msg.get("content") or "")
        if (
            len(content) <= preview_chars
            or content.startswith("BỊ CHẶN LẶP LỆNH")
            or content.startswith("[Đã rút gọn kết quả cũ của tool ")
        ):
            masked.append(msg)
            continue
        tool_name = msg.get("name") or "tool"
        snippet = _build_observation_snippet(content, preview_chars)
        new_msg = dict(msg)
        new_msg["content"] = f"[Đã rút gọn kết quả cũ của tool {tool_name}: {snippet}]"
        masked.append(new_msg)
    return masked


class OllamaClient:
    """Client gọi Ollama local giữ nóng 1 model duy nhất (Zero Swap Latency).

    - Hỗ trợ cả chế độ đồng bộ (`chat`) và phát trực tiếp từng token (`chat_stream`).
    - Hỗ trợ Structured Output qua JSON Schema (Pydantic).
    - Hỗ trợ bật/tắt Thinking (`think: true/false`) theo từng vai trò trên qwen3:14b.
    - Hỗ trợ Observation Masking nén kết quả tool cũ để giữ ngữ cảnh gọn nhẹ.
    - Hỗ trợ Idle Queue để các tác vụ nền (Self-Reflection, đặt tiêu đề) chỉ chạy khi GPU rảnh (OLLAMA_NUM_PARALLEL=1).
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        num_ctx: int | None = None,
        timeout_sec: int = 300,
    ) -> None:
        self.base_url = (base_url or get_ollama_base_url()).rstrip("/")
        self.model = model or get_model_name()
        self.num_ctx = num_ctx or get_num_ctx()
        self.timeout_sec = timeout_sec

        # Đồng bộ hóa Idle Queue tránh tranh GPU với phiên chat chính (OLLAMA_NUM_PARALLEL=1)
        self._fg_lock = threading.Lock()
        self._idle_cond = threading.Condition(self._fg_lock)
        self._active_foreground: int = 0
        self._idle_queue: queue.Queue[tuple[str, Callable[[], None]]] = queue.Queue()
        self._idle_worker_started = False

        # Hỗ trợ hủy tức thì request stream tới Ollama khi client disconnect / bấm nút Dừng
        # Tách riêng ngữ cảnh từng luồng (thread-local) để hủy foreground không ảnh hưởng Idle Queue.
        self._stream_lock = threading.Lock()
        self._thread_local = threading.local()
        self._cancel_event: threading.Event | None = None
        self._active_response: requests.Response | None = None

    @contextlib.contextmanager
    def cancellable_session(self, cancel_event: threading.Event | None = None) -> Iterator[threading.Event]:
        """Gắn cờ hủy cho lượt gọi hiện tại để đóng ngay kết nối Ollama khi người dùng dừng."""
        ev = cancel_event or threading.Event()
        prev_tl = getattr(self._thread_local, "cancel_event", None)
        self._thread_local.cancel_event = ev
        with self._stream_lock:
            prev_ev = self._cancel_event
            self._cancel_event = ev
        try:
            yield ev
        finally:
            self._thread_local.cancel_event = prev_tl
            with self._stream_lock:
                if self._cancel_event is ev:
                    self._active_response = None
                    self._cancel_event = prev_ev

    def _is_cancelled(self) -> bool:
        ev = getattr(self._thread_local, "cancel_event", None)
        return ev is not None and ev.is_set()

    def _check_cancelled(self) -> None:
        if self._is_cancelled():
            raise StreamCancelledError("Đã dừng phản hồi theo yêu cầu người dùng.")

    @staticmethod
    def _close_response_socket(resp: requests.Response) -> None:
        """Đóng gọn socket đọc đang chặn trên Windows (kết hợp shutdown + close an toàn)."""
        raw = getattr(resp, "raw", None)
        sock = None
        if raw is not None:
            conn = getattr(raw, "_connection", None)
            if conn is not None:
                sock = getattr(conn, "sock", None)
            if sock is None:
                fp = getattr(raw, "_fp", None)
                fp_raw = getattr(getattr(fp, "fp", None), "raw", None) if fp is not None else None
                sock = getattr(fp_raw, "_sock", None) if fp_raw is not None else None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
        try:
            resp.close()
        except Exception:
            pass

    def request_cancel(self, target_ev: threading.Event | None = None) -> bool:
        """Hủy ngay lập tức lượt sinh đang chạy (chỉ khi khớp phiên nếu truyền target_ev)."""
        resp: requests.Response | None = None
        with self._stream_lock:
            active_ev = self._cancel_event
            if target_ev is not None and active_ev is not target_ev:
                return False
            if active_ev is not None:
                active_ev.set()
            resp = self._active_response
            self._active_response = None
        if resp is not None:
            self._close_response_socket(resp)
            return True
        return active_ev is not None

    def _can_escalate_to_cloud(
        self,
        tools: list[dict[str, Any]] | None = None,
    ) -> bool:
        if tools:
            return False
        status = get_cloud_escalation_status()
        return bool(status["active"])

    def _should_escalate_error(self, exc: Exception) -> bool:
        if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
            return True
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            return exc.response.status_code >= 500
        return False

    def _cloud_chat(
        self,
        messages: list[dict[str, Any]],
        role_cfg: RoleInferenceConfig,
        json_schema: dict[str, Any] | None = None,
        on_event: EventCallback | None = None,
        emit_tokens: bool = True,
    ) -> dict[str, Any]:
        """Fallback tùy chọn sang API OpenAI-compatible (chỉ chạy khi bật flag + có API key)."""
        self._check_cancelled()
        cfg = get_cloud_escalation_config()
        payload: dict[str, Any] = {
            "model": cfg["model"],
            "messages": messages,
            "temperature": role_cfg.temperature,
            "top_p": role_cfg.top_p,
            "stream": False,
        }
        if json_schema is not None:
            payload["response_format"] = {"type": "json_object"}
        if on_event:
            on_event({"type": "status", "text": f"Ollama local tạm bận — chuyển sang Cloud ({cfg['model']})..."})
        resp = requests.post(
            f"{cfg['base_url']}/chat/completions",
            headers={
                "Authorization": f"Bearer {cfg['api_key']}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        content = ""
        if choices:
            content = str((choices[0].get("message") or {}).get("content") or "")
        if on_event and emit_tokens and content:
            on_event({"type": "token_delta", "text": content})
        return {
            "message": {"role": "assistant", "content": content},
            "provider": "cloud",
        }

    def is_busy(self) -> bool:
        """True nếu luồng trả lời chính đang sử dụng LLM."""
        with self._fg_lock:
            return self._active_foreground > 0

    @contextlib.contextmanager
    def foreground_session(self) -> Iterator[None]:
        """Đánh dấu luồng trả lời chính đang bận; giải phóng và đánh thức Idle Queue khi hoàn tất."""
        with self._idle_cond:
            self._active_foreground += 1
        try:
            yield
        finally:
            with self._idle_cond:
                self._active_foreground = max(0, self._active_foreground - 1)
                if self._active_foreground == 0:
                    self._idle_cond.notify_all()

    def _idle_worker_loop(self) -> None:
        while True:
            _, fn = self._idle_queue.get()
            try:
                with self._idle_cond:
                    while self._active_foreground > 0:
                        self._idle_cond.wait(timeout=0.5)
                fn()
            except Exception:
                pass
            finally:
                self._idle_queue.task_done()

    def enqueue_idle_task(self, name: str, fn: Callable[[], None]) -> None:
        """Đẩy tác vụ nền vào hàng đợi rảnh; chỉ thực thi khi không có phiên foreground nào đang chạy."""
        with self._fg_lock:
            if not self._idle_worker_started:
                t = threading.Thread(target=self._idle_worker_loop, name="ollama-idle-queue", daemon=True)
                t.start()
                self._idle_worker_started = True
        self._idle_queue.put((name, fn))

    def wait_idle_queue(self, timeout: float = 5.0) -> bool:
        """Chờ toàn bộ tác vụ trong hàng đợi rảnh hoàn tất (phục vụ kiểm thử/đồng bộ)."""
        done = threading.Event()

        def _joiner() -> None:
            self._idle_queue.join()
            done.set()

        t = threading.Thread(target=_joiner, daemon=True)
        t.start()
        return done.wait(timeout=timeout)

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        role_cfg: RoleInferenceConfig,
        stream: bool,
        json_schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": -1,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": role_cfg.temperature,
                "top_p": role_cfg.top_p,
                "top_k": role_cfg.top_k,
                "presence_penalty": role_cfg.presence_penalty,
            },
        }
        if "qwen3" in self.model.lower():
            payload["think"] = role_cfg.thinking
        if json_schema is not None:
            payload["format"] = json_schema
        if tools:
            payload["tools"] = tools
        return payload

    def chat(
        self,
        messages: list[dict[str, Any]],
        role_cfg: RoleInferenceConfig,
        json_schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self._check_cancelled()
        payload = self._build_payload(
            messages=messages,
            role_cfg=role_cfg,
            stream=False,
            json_schema=json_schema,
            tools=tools,
        )
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            self._check_cancelled()
            return resp.json()
        except (StreamCancelledError, UserCancelledError):
            raise
        except Exception as exc:
            self._check_cancelled()
            if self._can_escalate_to_cloud(tools=tools) and self._should_escalate_error(exc):
                return self._cloud_chat(
                    messages=messages,
                    role_cfg=role_cfg,
                    json_schema=json_schema,
                )
            raise

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        role_cfg: RoleInferenceConfig,
        tools: list[dict[str, Any]] | None = None,
        on_event: EventCallback | None = None,
        emit_tokens: bool = True,
    ) -> dict[str, Any]:
        """Stream trực tiếp từng mảnh suy luận (thinking) và câu trả lời (token) từ Ollama.
        Hỗ trợ hủy ngay lập tức qua `request_cancel()` (đóng socket để giải phóng GPU tức thì).
        """
        self._check_cancelled()
        # Nếu self.chat đã bị monkey-patch trong unit test, fallback về self.chat để giữ tương thích test
        if "chat" in self.__dict__:
            data = self.chat(messages=messages, role_cfg=role_cfg, tools=tools)
            self._check_cancelled()
            if on_event and emit_tokens:
                txt = data.get("message", {}).get("content") or ""
                if txt:
                    on_event({"type": "token_delta", "text": txt})
            return data

        payload = self._build_payload(
            messages=messages,
            role_cfg=role_cfg,
            stream=True,
            tools=tools,
        )
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        try:
            with requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=self.timeout_sec,
            ) as resp:
                tl_ev = getattr(self._thread_local, "cancel_event", None)
                if tl_ev is not None:
                    with self._stream_lock:
                        if self._cancel_event is tl_ev:
                            self._active_response = resp
                        cancelled_now = tl_ev.is_set()
                else:
                    cancelled_now = False
                if cancelled_now:
                    self._close_response_socket(resp)
                    raise StreamCancelledError("Đã dừng phản hồi theo yêu cầu người dùng.")
                try:
                    resp.raise_for_status()
                    for raw_line in resp.iter_lines(decode_unicode=False):
                        self._check_cancelled()
                        if not raw_line:
                            continue
                        chunk = json.loads(raw_line.decode("utf-8", errors="replace"))
                        msg = chunk.get("message") or {}

                        t_delta = msg.get("thinking")
                        if t_delta:
                            thinking_parts.append(t_delta)
                            if on_event:
                                on_event({"type": "thinking_delta", "text": t_delta})

                        c_delta = msg.get("content")
                        if c_delta:
                            content_parts.append(c_delta)
                            if on_event and emit_tokens:
                                on_event({"type": "token_delta", "text": c_delta})

                        t_calls = msg.get("tool_calls")
                        if t_calls:
                            tool_calls.extend(t_calls)

                        if chunk.get("done") and on_event:
                            ev_count = chunk.get("eval_count")
                            ev_dur = chunk.get("eval_duration")
                            if isinstance(ev_count, int) and isinstance(ev_dur, int) and ev_dur > 0:
                                on_event(
                                    {
                                        "type": "metrics",
                                        "eval_count": ev_count,
                                        "eval_duration_ns": ev_dur,
                                        "tok_per_sec": round(ev_count / (ev_dur / 1e9), 2),
                                    }
                                )
                    self._check_cancelled()
                except (StreamCancelledError, UserCancelledError):
                    raise
                except (requests.RequestException, OSError, AttributeError, ValueError):
                    if self._is_cancelled():
                        raise StreamCancelledError("Đã dừng phản hồi theo yêu cầu người dùng.")
                    raise
                finally:
                    with self._stream_lock:
                        if self._active_response is resp:
                            self._active_response = None
        except (StreamCancelledError, UserCancelledError):
            raise
        except Exception as exc:
            if self._is_cancelled():
                raise StreamCancelledError("Đã dừng phản hồi theo yêu cầu người dùng.") from exc
            if self._can_escalate_to_cloud(tools=tools) and self._should_escalate_error(exc):
                return self._cloud_chat(
                    messages=messages,
                    role_cfg=role_cfg,
                    on_event=on_event,
                    emit_tokens=emit_tokens,
                )
            raise

        assembled: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts),
        }
        if thinking_parts:
            assembled["thinking"] = "".join(thinking_parts)
        if tool_calls:
            assembled["tool_calls"] = tool_calls
        return {"message": assembled}

    def run_agent_loop(
        self,
        system_prompt: str,
        user_prompt: str,
        role_cfg: RoleInferenceConfig,
        tool_schemas: list[dict[str, Any]] | None = None,
        tool_handlers: dict[str, Callable[..., Any]] | None = None,
        max_tool_rounds: int = 8,
        on_event: EventCallback | None = None,
        emit_tokens: bool = True,
        keep_recent_tool_steps: int = 2,
    ) -> str:
        """Vòng lặp suy luận + gọi công cụ cho một agent chuyên môn (Static Prefix + Observation Masking)."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        handlers = tool_handlers or {}
        seen_signatures: dict[str, int] = {}

        for _ in range(max_tool_rounds):
            self._check_cancelled()
            # Nén kết quả tool cũ, giữ nguyên văn 2 bước gọi công cụ gần nhất
            outbound_messages = mask_old_tool_observations(
                messages, keep_recent_steps=keep_recent_tool_steps
            )
            if on_event is not None:
                data = self.chat_stream(
                    messages=outbound_messages,
                    role_cfg=role_cfg,
                    tools=tool_schemas or None,
                    on_event=on_event,
                    emit_tokens=emit_tokens,
                )
            else:
                data = self.chat(
                    messages=outbound_messages,
                    role_cfg=role_cfg,
                    tools=tool_schemas or None,
                )

            msg = data.get("message", {})
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                final_content = (msg.get("content") or "").strip()
                if final_content:
                    return final_content

                # Chống lỗi AI trả chuỗi rỗng "": ép 1 lượt tổng kết ngắn (tools=None, tắt thinking)
                self._check_cancelled()
                if on_event:
                    on_event({"type": "status", "text": "Đang tổng kết câu trả lời..."})
                summary_messages = list(
                    mask_old_tool_observations(messages, keep_recent_steps=keep_recent_tool_steps)
                )
                summary_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Hãy tổng kết ngắn gọn, rõ ràng kết quả bạn vừa xử lý để trả lời trực tiếp "
                            "cho người dùng (không gọi thêm công cụ)."
                        ),
                    }
                )
                summary_cfg = with_thinking_override(role_cfg, False, model_name=self.model)
                if on_event is not None:
                    summary_data = self.chat_stream(
                        messages=summary_messages,
                        role_cfg=summary_cfg,
                        tools=None,
                        on_event=on_event,
                        emit_tokens=emit_tokens,
                    )
                else:
                    summary_data = self.chat(
                        messages=summary_messages,
                        role_cfg=summary_cfg,
                        tools=None,
                    )
                fallback_text = (summary_data.get("message", {}).get("content") or "").strip()
                if fallback_text:
                    return fallback_text
                fallback_msg = (
                    "Đã hoàn tất xử lý yêu cầu, nhưng mô hình chưa xuất được phần tóm tắt. "
                    "Bạn có thể hỏi tiếp để mình trình bày chi tiết hơn."
                )
                if on_event and emit_tokens:
                    on_event({"type": "token_delta", "text": fallback_msg})
                return fallback_msg

            # Nếu model vừa sinh nháp chữ vừa gọi tool, xóa phần chữ nháp trên giao diện để chờ câu chốt cuối
            if on_event and emit_tokens and msg.get("content"):
                on_event({"type": "reset_answer"})

            for call in tool_calls:
                self._check_cancelled()
                fn = call.get("function", {})
                name = fn.get("name", "")
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args = {}
                else:
                    args = raw_args or {}

                signature = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
                seen_signatures[signature] = seen_signatures.get(signature, 0) + 1

                if seen_signatures[signature] > 1:
                    result_text = (
                        f"BỊ CHẶN LẶP LỆNH: Bạn vừa gọi lại nguyên văn `{name}` với cùng bộ tham số. "
                        "Bắt buộc phải thay đổi tham số/cách tiếp cận hoặc tổng hợp kết quả trả lời người dùng ngay."
                    )
                else:
                    handler = handlers.get(name)
                    if handler is None:
                        result_text = f"Lỗi: Công cụ '{name}' không được cấp cho vai trò {role_cfg.role_id}."
                    else:
                        if on_event:
                            on_event(
                                {
                                    "type": "tool_start",
                                    "tool": name,
                                    "label": describe_tool_call(name, args),
                                }
                            )
                        try:
                            result = handler(**args)
                            result_text = (
                                result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                            )
                        except (StreamCancelledError, UserCancelledError):
                            # Hủy stream hoặc bấm Bỏ qua Mức Vàng -> dừng ngay lập tức không đẩy ngược vào LLM
                            raise
                        except Exception as exc:
                            result_text = f"Lỗi thực thi {name}: {exc}"
                        finally:
                            if on_event:
                                on_event({"type": "tool_end", "tool": name})

                messages.append({"role": "tool", "name": name, "content": result_text})

        return "Cảnh báo: Agent đã đạt giới hạn vòng gọi công cụ tối đa."
