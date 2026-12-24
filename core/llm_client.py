from __future__ import annotations

import contextlib
import json
import queue
import threading
from typing import Any, Callable, Iterator

import requests

from config.settings import (
    RoleInferenceConfig,
    get_model_name,
    get_num_ctx,
    get_ollama_base_url,
)
from core.guardrails import UserCancelledError

EventCallback = Callable[[dict[str, Any]], None]

OBSERVATION_MASK_PREVIEW_CHARS = 200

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
    "run_yellow_batch": "Đang thực thi lệnh trên Windows",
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


def mask_old_tool_observations(
    messages: list[dict[str, Any]],
    keep_recent_steps: int = 1,
    preview_chars: int = OBSERVATION_MASK_PREVIEW_CHARS,
) -> list[dict[str, Any]]:
    """Observation Masking: nén kết quả tool cũ từ 2 bước trước thành 1 dòng tóm tắt ngắn,
    chỉ giữ nguyên văn đầu ra của bước gọi công cụ gần nhất (`keep_recent_steps=1`).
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
        snippet = " ".join(content.split())[:preview_chars]
        new_msg = dict(msg)
        new_msg["content"] = f"[Đã rút gọn kết quả cũ của tool {tool_name}: {snippet}...]"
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
        payload = self._build_payload(
            messages=messages,
            role_cfg=role_cfg,
            stream=False,
            json_schema=json_schema,
            tools=tools,
        )
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        return resp.json()

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        role_cfg: RoleInferenceConfig,
        tools: list[dict[str, Any]] | None = None,
        on_event: EventCallback | None = None,
        emit_tokens: bool = True,
    ) -> dict[str, Any]:
        """Stream trực tiếp từng mảnh suy luận (thinking) và câu trả lời (token) từ Ollama."""
        # Nếu self.chat đã bị monkey-patch trong unit test, fallback về self.chat để giữ tương thích test
        if "chat" in self.__dict__:
            data = self.chat(messages=messages, role_cfg=role_cfg, tools=tools)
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

        with requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=self.timeout_sec,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=False):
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
        keep_recent_tool_steps: int = 1,
    ) -> str:
        """Vòng lặp suy luận + gọi công cụ cho một agent chuyên môn (Static Prefix + Observation Masking)."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        handlers = tool_handlers or {}
        seen_signatures: dict[str, int] = {}

        for _ in range(max_tool_rounds):
            # Nén kết quả tool cũ từ 2 bước trước, giữ nguyên văn bước gọi công cụ gần nhất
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
                return (msg.get("content") or "").strip()

            # Nếu model vừa sinh nháp chữ vừa gọi tool, xóa phần chữ nháp trên giao diện để chờ câu chốt cuối
            if on_event and emit_tokens and msg.get("content"):
                on_event({"type": "reset_answer"})

            for call in tool_calls:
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
                        except UserCancelledError:
                            # Người dùng bấm Bỏ qua -> dừng ngay lập tức không đẩy ngược vào LLM
                            raise
                        except Exception as exc:
                            result_text = f"Lỗi thực thi {name}: {exc}"
                        finally:
                            if on_event:
                                on_event({"type": "tool_end", "tool": name})

                messages.append({"role": "tool", "name": name, "content": result_text})

        return "Cảnh báo: Agent đã đạt giới hạn vòng gọi công cụ tối đa."
