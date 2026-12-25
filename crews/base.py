from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from config.settings import RoleInferenceConfig, get_role_config, with_thinking_override
from core.llm_client import EventCallback, OllamaClient
from core.tools import ToolRegistry

ANTI_HALLUCINATION_RULES = """
NGUYÊN TẮC CHỐNG BỊA & CHỐNG LẶP LỖI BẮT BUỘC:
1. Không tự tính nhẩm: Mọi số liệu thống kê/tài chính bắt buộc phải tính bằng script Python.
2. Bắt buộc bám nguồn: Mọi ý chính từ web/tài liệu phải kèm tên file, số trang hoặc URL gốc.
   Nếu công cụ không truy xuất được dữ liệu, trả lời nguyên văn: "Không tìm thấy dữ liệu xác thực".
3. Chỉ dùng đúng các công cụ được cấp; tuyệt đối không bịa kết quả thực thi.
4. Nếu lệnh hoặc code trả về lỗi, bắt buộc phải thay đổi cách tiếp cận hoặc sửa tham số, không gọi lại nguyên văn lệnh vừa thất bại.
""".strip()


@dataclass
class AgentRunOutput:
    role_id: str
    role_name: str
    content: str


def _merge_tools_from_roles(
    tool_registry: ToolRegistry,
    source_role_ids: Sequence[str],
    exclude_tools: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Callable[..., Any]]]:
    """Gộp danh sách công cụ từ nhiều vai trò cũ trong core/tools.py (không trùng lặp, giữ nguyên thứ tự)."""
    excluded = exclude_tools or set()
    merged_schemas: list[dict[str, Any]] = []
    merged_handlers: dict[str, Callable[..., Any]] = {}
    seen: set[str] = set()

    for rid in source_role_ids:
        schemas, handlers = tool_registry.get_tools_for_role(rid)
        for schema in schemas:
            name = schema.get("function", {}).get("name", "")
            if not name or name in seen or name in excluded:
                continue
            if name in handlers:
                seen.add(name)
                merged_schemas.append(schema)
                merged_handlers[name] = handlers[name]
    return merged_schemas, merged_handlers


class RoleAgent:
    """Agent chuyên môn tinh gọn (SysAdmin / Dev / Research / Study) với Static Prefix Caching."""

    def __init__(
        self,
        role_id: str,
        system_prompt: str,
        llm_client: OllamaClient,
        tool_registry: ToolRegistry,
        tool_role_ids: Sequence[str] | None = None,
        exclude_tools: set[str] | None = None,
    ) -> None:
        self.role_id = role_id
        self.llm = llm_client
        self.role_cfg = get_role_config(role_id, model_name=llm_client.model)
        source_roles = tuple(tool_role_ids) if tool_role_ids else (role_id,)
        self.tool_schemas, self.tool_handlers = _merge_tools_from_roles(
            tool_registry, source_roles, exclude_tools=exclude_tools
        )
        # Static Prefix: cố định phần quy tắc bất biến & định nghĩa vai trò ở đầu system prompt
        # để Ollama tái sử dụng KV Cache giữa các lượt gọi.
        self.system_prompt = f"{ANTI_HALLUCINATION_RULES}\n\n{system_prompt.strip()}"

    def run(
        self,
        task_prompt: str,
        max_tool_rounds: int = 8,
        on_event: EventCallback | None = None,
        emit_tokens: bool = True,
        dynamic_context: str = "",
        exclude_tools: set[str] | None = None,
        deep_think: bool | None = None,
        role_cfg_override: RoleInferenceConfig | None = None,
    ) -> AgentRunOutput:
        # Đẩy phần động (ngày giờ hệ thống, bộ nhớ, kết quả RAG) sang tin nhắn user
        # để giữ nguyên Static Prefix trong system_prompt.
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M (%A)")
        user_parts = [f"[Thời gian hệ thống hiện tại trên máy: {now_str}]"]
        if dynamic_context and dynamic_context.strip():
            user_parts.append(dynamic_context.strip())
        user_parts.append(task_prompt.strip())
        full_user_prompt = "\n\n".join(user_parts)

        if exclude_tools:
            schemas = [
                s for s in self.tool_schemas
                if s.get("function", {}).get("name") not in exclude_tools
            ]
            handlers = {
                k: v for k, v in self.tool_handlers.items() if k not in exclude_tools
            }
        else:
            schemas = self.tool_schemas
            handlers = self.tool_handlers

        effective_cfg = role_cfg_override or (
            with_thinking_override(self.role_cfg, deep_think, model_name=self.llm.model)
            if deep_think is not None
            else self.role_cfg
        )

        content = self.llm.run_agent_loop(
            system_prompt=self.system_prompt,
            user_prompt=full_user_prompt,
            role_cfg=effective_cfg,
            tool_schemas=schemas,
            tool_handlers=handlers,
            max_tool_rounds=max_tool_rounds,
            on_event=on_event,
            emit_tokens=emit_tokens,
        )
        return AgentRunOutput(role_id=self.role_id, role_name=effective_cfg.name, content=content)
