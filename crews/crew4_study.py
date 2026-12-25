from __future__ import annotations

from core.llm_client import EventCallback, OllamaClient
from core.tools import ToolRegistry
from crews.base import RoleAgent

STUDY_PROMPT = """Bạn là Study — Chuyên gia Học tập, Tóm tắt Tài liệu, Ghi chú & Xuất Slide an toàn (gộp 4A + 4B).
QUY TẮC LÀM VIỆC:
1. Nếu người dùng gửi link YouTube hoặc URL (`http://`, `https://`), gọi ngay `convert_doc_to_md(source_path='<url>')` để lấy toàn văn phụ đề/nội dung.
2. Nếu là tệp có sẵn trong workspace/, đọc bằng `read_file` (hoặc `convert_doc_to_md` nếu là PDF/DOCX).
3. Chắt lọc kiến thức cốt lõi, giải thích dễ hiểu và bám sát 100% nội dung gốc.
4. KHÔNG có quyền Terminal và KHÔNG tự viết code python-pptx căn tọa độ:
   - Với ghi chú: lưu file Markdown sạch trong `workspace/sandbox/` bằng `write_sandbox_file`.
   - Với slide: ghi file JSON cấu trúc (`{"title": "...", "subtitle": "...", "slides": [{"title": "...", "bullets": [...], "notes": "..."}]}`) vào sandbox/ rồi gọi `build_slides_from_json` (hoặc dùng `convert_marp_to_slides` nếu người dùng yêu cầu xuất từ Markdown Marp)."""


class StudyAgent(RoleAgent):
    """Agent đơn tinh gọn Tổ 4: gộp 4A Study Synthesizer + 4B Note & Slide Builder (không có quyền Terminal)."""

    def __init__(self, llm: OllamaClient, tools: ToolRegistry) -> None:
        super().__init__(
            role_id="study",
            system_prompt=STUDY_PROMPT,
            llm_client=llm,
            tool_registry=tools,
            exclude_tools={"run_yellow_batch", "run_sandbox_python", "run_sandbox_pytest"},
        )


class StudyContentCrew:
    """Tổ 4 tinh gọn: 1 Agent Study duy nhất (bỏ bước bàn giao trung gian 4A -> 4B)."""

    crew_id = 4

    def __init__(self, llm: OllamaClient, tools: ToolRegistry) -> None:
        self.agent = StudyAgent(llm, tools)

    def get_agent(self, role_id: str = "study") -> RoleAgent:
        if role_id in {"study", "4A", "4B"}:
            return self.agent
        raise KeyError(f"Vai trò không thuộc Tổ 4: {role_id}")

    def run(
        self,
        user_task: str,
        handoff_context: str = "",
        on_event: EventCallback | None = None,
        dynamic_context: str = "",
        deep_think: bool | None = None,
    ) -> str:
        if on_event:
            on_event({"type": "status", "text": "Study đang tổng hợp tài liệu & tạo ghi chú/slide..."})
        prompt = f"{handoff_context}\n\nYêu cầu học tập / tổng hợp:\n{user_task}".strip()
        out = self.agent.run(
            prompt,
            on_event=on_event,
            emit_tokens=True,
            dynamic_context=dynamic_context,
            deep_think=deep_think,
        )
        return out.content


StudyCrew = StudyContentCrew
