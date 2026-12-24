from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from core.guardrails import PermissionGuardrails

MAX_BRIEF_WORDS = 1500


@dataclass
class HandoffPackage:
    brief_text: str
    raw_files: list[Path]


class HandoffManager:
    """Quản lý giao tiếp một chiều giữa các tổ qua workspace/handoff/ ở chế độ chain.

    Quy ước bắt buộc (Mục 1):
    - brief.md: Tóm tắt ngữ cảnh, cấu trúc dữ liệu, yêu cầu đầu ra (giới hạn < 1.500 từ)
      để nạp trực tiếp vào prompt của tổ sau.
    - Tệp dữ liệu thô (.csv, .json, .md dài): Lưu riêng trong workspace/handoff/;
      tổ sau chỉ đọc/xử lý qua script Python, tuyệt đối không nhồi thẳng vào prompt.
    """

    def __init__(self, guardrails: PermissionGuardrails) -> None:
        self.guardrails = guardrails
        self.handoff_dir = guardrails.handoff_root
        self.brief_path = self.handoff_dir / "brief.md"

    def write_brief(self, content: str, strict: bool = True) -> Path:
        words = content.split()
        if len(words) > MAX_BRIEF_WORDS:
            if strict:
                raise ValueError(
                    f"brief.md vượt giới hạn {MAX_BRIEF_WORDS} từ ({len(words)} từ). "
                    "Hãy lưu dữ liệu thô thành tệp riêng trong workspace/handoff/ và rút gọn brief.md."
                )
            content = " ".join(words[:MAX_BRIEF_WORDS]) + "\n\n[...Đã cắt gọn về dưới 1.500 từ...]"

        safe_path = self.guardrails.assert_in_handoff("brief.md")
        safe_path.write_text(content, encoding="utf-8")
        return safe_path

    def write_raw_file(self, filename: str, content: str) -> Path:
        if filename.strip().lower() == "brief.md":
            return self.write_brief(content)
        safe_path = self.guardrails.assert_in_handoff(filename)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        safe_path.write_text(content, encoding="utf-8")
        return safe_path

    def load_package(self) -> HandoffPackage:
        brief_text = ""
        if self.brief_path.exists():
            brief_text = self.brief_path.read_text(encoding="utf-8")

        raw_files = sorted(
            p for p in self.handoff_dir.iterdir()
            if p.is_file() and p.name.lower() != "brief.md"
        )
        return HandoffPackage(brief_text=brief_text, raw_files=raw_files)

    def format_prompt_context(self) -> str:
        """Tạo khối ngữ cảnh bàn giao an toàn cho tổ chạy sau (chỉ nạp brief.md + danh sách path file thô)."""
        pkg = self.load_package()
        if not pkg.brief_text and not pkg.raw_files:
            return ""
        parts = ["=== NGỮ CẢNH BÀN GIAO TỪ TỔ TRƯỚC (workspace/handoff/brief.md) ==="]
        parts.append(pkg.brief_text or "(Chưa có brief.md)")
        if pkg.raw_files:
            parts.append("\n=== DANH SÁCH TỆP DỮ LIỆU THÔ (CHỈ ĐỌC BẰNG SCRIPT PYTHON, KHÔNG NHỒI PROMPT) ===")
            for f in pkg.raw_files:
                parts.append(f"- {f}")
        return "\n".join(parts)

    def clear(self) -> None:
        for item in self.handoff_dir.iterdir():
            if item.is_file():
                item.unlink()
