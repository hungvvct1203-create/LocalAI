from __future__ import annotations

import subprocess
import sys

from core.llm_client import EventCallback, OllamaClient
from core.tools import ToolRegistry
from crews.base import RoleAgent

MAX_QA_ROUNDS = 2

DEV_PROMPT = """Bạn là Dev — Chuyên gia Thiết kế, Lập trình & Sửa lỗi Python trong hộp cát (gộp 2A TechLead + 2B Coder).
QUY TẮC LÀM VIỆC:
1. Đọc mã nguồn hiện có bằng `read_file` / `list_dir` (phân trang) và tra cứu tài liệu kỹ thuật bằng `web_search` khi cần.
2. Viết mã nguồn sạch, rõ ràng, kèm file test pytest (khi phù hợp) vào `workspace/sandbox/` bằng `write_sandbox_file` (hệ thống tự chụp Git Auto-Snapshot ở tầng code khi ghi đè).
3. Tự chạy kiểm thử sơ bộ bằng `run_sandbox_python` trước khi kết luận.
4. Khi nhận traceback lỗi từ pytest, phân tích nguyên nhân gốc rễ, sửa dứt điểm mã nguồn và không lặp lại cách làm đã thất bại."""


class DevAgent(RoleAgent):
    """Agent đơn tinh gọn Tổ 2: gộp 2A TechLead + 2B Coder."""

    def __init__(self, llm: OllamaClient, tools: ToolRegistry) -> None:
        super().__init__(
            role_id="dev",
            system_prompt=DEV_PROMPT,
            llm_client=llm,
            tool_registry=tools,
            tool_role_ids=("2A", "2B"),
        )


class DevCrew:
    """Tổ 2 tinh gọn: DevAgent + chạy pytest trực tiếp bằng Python (0ms LLM), chỉ gọi LLM sửa khi pytest fail (tối đa 2 vòng)."""

    crew_id = 2

    def __init__(self, llm: OllamaClient, tools: ToolRegistry) -> None:
        self.tools = tools
        self.agent = DevAgent(llm, tools)

    def get_agent(self, role_id: str = "dev") -> RoleAgent:
        if role_id in {"dev", "2A", "2B", "2C"}:
            return self.agent
        raise KeyError(f"Vai trò không thuộc Tổ 2: {role_id}")

    def _run_pytest_direct(self, target: str = ".") -> tuple[int, str]:
        """Chạy pytest trực tiếp trong sandbox bằng Python (0ms LLM), tước biến nhạy cảm & cắt gọn output."""
        sandbox_root = self.tools.guardrails.sandbox_root
        clean_env = self.tools.guardrails.build_sanitized_env()
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", target, "-q", "--tb=short"],
                cwd=str(sandbox_root),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
            truncated = self.tools.guardrails.truncate_terminal_output(combined)
            return proc.returncode, truncated
        except subprocess.TimeoutExpired:
            return 1, "Lỗi: pytest vượt quá thời gian chờ 60 giây."
        except Exception as exc:
            return 1, f"Lỗi khi chạy pytest trực tiếp: {exc}"

    def run(
        self,
        user_task: str,
        handoff_context: str = "",
        on_event: EventCallback | None = None,
        dynamic_context: str = "",
        deep_think: bool | None = None,
    ) -> str:
        if on_event:
            on_event({"type": "status", "text": "Dev đang thiết kế và triển khai mã nguồn..."})

        initial_prompt = f"{handoff_context}\n\nYêu cầu lập trình:\n{user_task}".strip()
        dev_out = self.agent.run(
            initial_prompt,
            on_event=on_event,
            emit_tokens=True,
            dynamic_context=dynamic_context,
            deep_think=deep_think,
        )

        # Chạy pytest trực tiếp bằng Python trước (0ms LLM)
        if on_event:
            on_event({"type": "tool_start", "tool": "run_sandbox_pytest", "label": "Đang chạy pytest trực tiếp (0ms LLM)"})
        exit_code, pytest_output = self._run_pytest_direct()
        if on_event:
            on_event({"type": "tool_end", "tool": "run_sandbox_pytest"})

        qa_summary = ""
        if exit_code == 0:
            qa_summary = f"QA_STATUS: PASS\n{pytest_output}"
        elif exit_code == 5:
            # Pytest exit code 5: không có file test nào được thu thập trong sandbox
            qa_summary = "QA_STATUS: SKIPPED (Không có tệp test pytest trong sandbox)"
        else:
            # Chỉ gọi LLM phân tích & sửa lỗi khi pytest thất bại (tối đa MAX_QA_ROUNDS = 2 vòng sửa)
            for fix_round in range(1, MAX_QA_ROUNDS + 1):
                if on_event:
                    on_event(
                        {
                            "type": "status",
                            "text": f"pytest thất bại — Dev đang phân tích & sửa lỗi (vòng {fix_round}/{MAX_QA_ROUNDS})...",
                        }
                    )
                    on_event(
                        {
                            "type": "token_delta",
                            "text": f"\n\n---\n**Kiểm thử pytest thất bại — đang tự động sửa lỗi (vòng {fix_round}/{MAX_QA_ROUNDS}):**\n\n",
                        }
                    )
                fix_prompt = (
                    f"Yêu cầu gốc:\n{user_task}\n\n"
                    f"Triển khai trước đó:\n{dev_out.content}\n\n"
                    f"Kết quả pytest thất bại (exit_code={exit_code}, vòng sửa {fix_round}/{MAX_QA_ROUNDS}):\n"
                    f"{pytest_output}\n\n"
                    "Hãy phân tích traceback trên, sửa dứt điểm lỗi trong mã nguồn/test và báo ngắn gọn những gì đã sửa."
                )
                dev_out = self.agent.run(
                    fix_prompt,
                    on_event=on_event,
                    emit_tokens=True,
                    dynamic_context=dynamic_context,
                    deep_think=deep_think,
                )

                if on_event:
                    on_event(
                        {
                            "type": "tool_start",
                            "tool": "run_sandbox_pytest",
                            "label": f"Đang chạy lại pytest sau vòng sửa {fix_round}",
                        }
                    )
                exit_code, pytest_output = self._run_pytest_direct()
                if on_event:
                    on_event({"type": "tool_end", "tool": "run_sandbox_pytest"})

                if exit_code == 0:
                    qa_summary = f"QA_STATUS: PASS (sau {fix_round} vòng sửa)\n{pytest_output}"
                    break
            else:
                qa_summary = f"QA_STATUS: FAIL (exit_code={exit_code} sau {MAX_QA_ROUNDS} vòng sửa)\n{pytest_output}"

        qa_block = f"\n\n**Kiểm thử pytest:** {qa_summary}"
        if on_event:
            on_event({"type": "token_delta", "text": qa_block})
        final_text = f"{dev_out.content}{qa_block}".strip()
        return final_text
