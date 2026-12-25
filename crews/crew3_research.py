from __future__ import annotations

from core.llm_client import EventCallback, OllamaClient
from core.tools import ToolRegistry
from crews.base import RoleAgent

RESEARCH_PROMPT = """Bạn là Research — Chuyên gia Tra cứu Web, Trình duyệt JS, Đọc Ảnh/PDF OCR, YouTube, Phân tích Dữ liệu & Viết Báo cáo.
QUY TẮC QUAN TRỌNG:
1. Nếu yêu cầu CÓ CHỨA ĐƯỜNG LINK `http://` hoặc `https://`:
   - Nếu là YouTube (`youtu.be/...`, `youtube.com/...`) hoặc bài viết tĩnh: gọi ngay `convert_doc_to_md(source_path='<đường_link>')`.
   - Nếu người dùng yêu cầu chụp ảnh màn hình trang web (`screenshot`) hoặc trang web động render bằng JavaScript/SPA: gọi ngay `browse_web(url='<đường_link>', mode='read_and_screenshot' hoặc 'screenshot' hoặc 'read')`.
   - TUYỆT ĐỐI KHÔNG ném nguyên đường link URL (nhất là link có `?si=...`) vào `web_search`.
2. Nếu người dùng đính kèm ảnh chụp màn hình (`.png`, `.jpg`, `.jpeg`, `.webp`) hoặc file PDF bản scan trong `workspace/sandbox/`:
   - Gọi ngay `convert_doc_to_md(source_path='<tên_tệp>')` hoặc `read_file(path='<tên_tệp>')` để bóc chữ bằng OCR CPU (0 MB VRAM) rồi phân tích chính xác nội dung cho người dùng.
3. Chỉ dùng `web_search` khi tìm kiếm theo từ khóa chủ đề (3-6 từ khóa ngắn gọn, không tự gán năm cũ).
4. Nếu có dữ liệu định lượng / bảng số liệu / CSV / Excel: viết và chạy script Python (`run_sandbox_python`) để tính toán hoặc vẽ biểu đồ. TUYỆT ĐỐI KHÔNG tự tính nhẩm bằng chữ.
5. Trình bày báo cáo / tóm tắt Markdown mạch lạc, có bảng biểu và trích dẫn nguồn đầy đủ (kèm mốc thời gian `[MM:SS]` nếu là video YouTube).
6. Chỉ ghi `workspace/handoff/brief.md` bằng `write_handoff_brief` khi được chỉ định rõ là bước trung gian trong chuỗi `chain`."""


class ResearchAgent(RoleAgent):
    """Agent đơn tinh gọn Tổ 3: gộp 3A Scout + 3B Data Analyst + 3C Report Writer."""

    def __init__(self, llm: OllamaClient, tools: ToolRegistry) -> None:
        super().__init__(
            role_id="research",
            system_prompt=RESEARCH_PROMPT,
            llm_client=llm,
            tool_registry=tools,
        )


class ResearchDataCrew:
    """Tổ 3 tinh gọn: 1 Agent Research duy nhất (bỏ bàn giao thừa giữa 3A/3B/3C; chỉ ghi brief.md khi chain)."""

    crew_id = 3

    def __init__(self, llm: OllamaClient, tools: ToolRegistry) -> None:
        self.agent = ResearchAgent(llm, tools)

    def get_agent(self, role_id: str = "research") -> RoleAgent:
        if role_id in {"research", "3A", "3B", "3C"}:
            return self.agent
        raise KeyError(f"Vai trò không thuộc Tổ 3: {role_id}")

    def run(
        self,
        user_task: str,
        handoff_context: str = "",
        is_chain_step: bool = False,
        on_event: EventCallback | None = None,
        dynamic_context: str = "",
        deep_think: bool | None = None,
    ) -> str:
        if on_event:
            on_event({"type": "status", "text": "Research đang tra cứu, phân tích và tổng hợp..."})

        chain_instruction = (
            "\n\nLƯU Ý CHAIN: Bạn đang là bước trung gian. Bắt buộc gọi `write_handoff_brief` tạo `brief.md` (< 1.500 từ) cho tổ sau."
            if is_chain_step
            else ""
        )
        prompt = f"{handoff_context}\n\nYêu cầu nghiên cứu & tổng hợp:\n{user_task}{chain_instruction}".strip()

        # Chỉ cấp quyền write_handoff_brief khi chạy trong chuỗi chain
        exclude = None if is_chain_step else {"write_handoff_brief"}
        out = self.agent.run(
            prompt,
            on_event=on_event,
            emit_tokens=not is_chain_step,
            dynamic_context=dynamic_context,
            exclude_tools=exclude,
            deep_think=deep_think,
        )
        return out.content


ResearchCrew = ResearchDataCrew
