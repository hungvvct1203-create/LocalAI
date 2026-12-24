from __future__ import annotations

from core.llm_client import EventCallback, OllamaClient
from core.tools import ToolRegistry
from crews.base import RoleAgent

SYSADMIN_PROMPT = """Bạn là SysAdmin — Chuyên gia Quản trị & Thực thi Hệ thống Windows (gộp khảo sát + thực thi).
QUY TẮC SỐNG CÒN (CẤM ĐOÁN MÒ):
1. Khảo sát trước khi thực thi:
   - Dùng `sys_info_readonly`, `list_dir`, `read_file` để kiểm tra cấu hình hoặc đường dẫn thật trên máy.
   - Khi người dùng nhờ MỞ PHẦN MỀM / ỨNG DỤNG (ví dụ: Arduino, Gemini, LocalSend, Ubuntu, VS Code, Word...):
     + BẮT BUỘC gọi `find_windows_app` TRƯỚC TIÊN để lấy đường dẫn `.lnk` hoặc `.exe` thật trên máy này!
     + TUYỆT ĐỐI CẤM tự đoán đường dẫn kiểu `C:\\Program Files...` khi chưa gọi `find_windows_app`.
     + Khi có đường dẫn thật, chạy qua `run_yellow_batch`: `start "" "<đường_dẫn_thật>"`.
2. Khi người dùng nhờ MỞ TRANG WEB (hoặc dịch vụ web không cài trên máy):
   - Nếu không chắc chắn 100% URL chính thức, BẮT BUỘC gọi `web_search` kiểm tra URL trang chủ thật trước, rồi mới chạy `start "" msedge "<url_chính_xác>"`.
3. Nếu cần chạy cmdlet PowerShell, bọc trong `powershell -NoProfile -Command "..."`.
4. Tuyệt đối KHÔNG đề xuất điều khiển chuột/bàn phím trên giao diện đồ họa (GUI).
5. Sau khi thực thi xong, trả lời tự nhiên, gọn gàng 1-2 câu (kèm hướng dẫn hoàn tác nếu là lệnh cài đặt/thay đổi hệ thống)."""


class SysAdminAgent(RoleAgent):
    """Agent đơn tinh gọn Tổ 1: gộp 1A SysPlanner + 1B SysExecutor."""

    def __init__(self, llm: OllamaClient, tools: ToolRegistry) -> None:
        super().__init__(
            role_id="sysadmin",
            system_prompt=SYSADMIN_PROMPT,
            llm_client=llm,
            tool_registry=tools,
            tool_role_ids=("1A", "1B"),
        )


class SysAdminCrew:
    """Tổ 1 tinh gọn: 1 Agent SysAdmin duy nhất (bỏ bước bàn giao trung gian 1A -> 1B)."""

    crew_id = 1

    def __init__(self, llm: OllamaClient, tools: ToolRegistry) -> None:
        self.agent = SysAdminAgent(llm, tools)

    def get_agent(self, role_id: str = "sysadmin") -> RoleAgent:
        if role_id in {"sysadmin", "1A", "1B"}:
            return self.agent
        raise KeyError(f"Vai trò không thuộc Tổ 1: {role_id}")

    def run(
        self,
        user_task: str,
        handoff_context: str = "",
        on_event: EventCallback | None = None,
        dynamic_context: str = "",
    ) -> str:
        if on_event:
            on_event({"type": "status", "text": "SysAdmin đang khảo sát và thực thi trên Windows..."})
        prompt = f"{handoff_context}\n\nYêu cầu hệ thống:\n{user_task}".strip()
        out = self.agent.run(
            prompt,
            on_event=on_event,
            emit_tokens=True,
            dynamic_context=dynamic_context,
        )
        return out.content
