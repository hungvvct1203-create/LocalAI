from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

MAX_MEMORY_ITEMS = 30
MAX_LESSON_ITEMS = 30

# 1. Mẫu thông tin hồ sơ cá nhân
_FACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?:mình|tôi|anh|em)\s+tên\s+(?:là\s+)?([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
            re.UNICODE,
        ),
        "Tên người dùng: {0}",
    ),
    (
        re.compile(
            r"(?:mình|tôi)\s+(?:đang\s+)?học\s+(?:ở|tại|trường|ngành)\s+([^\.,;\n]{2,60})",
            re.IGNORECASE | re.UNICODE,
        ),
        "Học tập: {0}",
    ),
    (
        re.compile(
            r"(?:mình|tôi)\s+(?:đang\s+)?làm\s+(?:nghề|về|ở|tại)\s+([^\.,;\n]{2,60})",
            re.IGNORECASE | re.UNICODE,
        ),
        "Công việc: {0}",
    ),
    (
        re.compile(
            r"hãy\s+nhớ\s+(?:rằng\s+|là\s+|giúp\s+mình\s+|giúp\s+tôi\s+)?([^\n\.]{4,140})",
            re.IGNORECASE | re.UNICODE,
        ),
        "Ghi nhớ: {0}",
    ),
]

# 2. Mẫu nhận diện trực tiếp khi người dùng dạy quy tắc / sửa lưng / đặt thói quen
_DIRECT_LESSON_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:lần\s+sau|từ\s+giờ|từ\s+nay|về\s+sau)\s+([^\n\.!]{5,150})", re.IGNORECASE | re.UNICODE),
    re.compile(r"(?:đừng\s+bao\s+giờ|nhớ\s+đừng|không\s+được)\s+([^\n\.!]{5,150})", re.IGNORECASE | re.UNICODE),
    re.compile(r"(?:hãy\s+luôn|luôn\s+luôn)\s+([^\n\.!]{5,150})", re.IGNORECASE | re.UNICODE),
]

# Tín hiệu kích hoạt LLM tự phản tư (Self-Reflection) ở luồng nền khi người dùng phàn nàn / góp ý
_FEEDBACK_CUE_RE = re.compile(
    r"\b(sai\s+rồi|chưa\s+đúng|không\s+đúng|dài\s+quá|rườm\s+rà|ngắn\s+gọn\s+thôi|"
    r"lần\s+sau|từ\s+giờ|từ\s+nay|đừng\s+viết|đừng\s+dùng|không\s+thích|sửa\s+lại\s+cách|"
    r"xưng\s+hô|gọi\s+mình\s+là|gọi\s+tôi\s+là)\b",
    re.IGNORECASE | re.UNICODE,
)


class ReflectionOutcome(BaseModel):
    should_learn: bool = Field(
        description="True nếu người dùng vừa góp ý phong cách, sửa sai thói quen hoặc dạy quy tắc lâu dài"
    )
    lesson: str = Field(
        default="",
        description="1 câu quy tắc ngắn gọn dưới 25 từ để AI áp dụng cho các lần sau (rỗng nếu should_learn=False)",
    )


REFLECTION_SYSTEM_PROMPT = """Bạn là bộ tự rút kinh nghiệm (Self-Reflection) của trợ lý LocalAI.
Đọc lời nhắn của người dùng: nếu họ đang sửa sai, phàn nàn cách trả lời hoặc dặn dò thói quen/quy tắc cho các lần sau, hãy đúc kết thành 1 câu quy tắc hành động ngắn gọn (dưới 25 từ) ở ngôi mệnh lệnh (VD: "Trả lời ngắn gọn dưới 5 gạch đầu dòng, không mở bài rườm rà").
Nếu chỉ là câu hỏi công việc một lần bình thường, đặt should_learn=false. Chỉ xuất JSON."""


class UserMemoryStore:
    """Bộ nhớ cá nhân + Tự học từ phản hồi & lời sửa sai lưu tại workspace/user_memory.json."""

    def __init__(self, workspace_root: Path) -> None:
        self.file_path = (workspace_root / "user_memory.json").resolve()
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _read_data(self) -> dict[str, list[str]]:
        if not self.file_path.exists():
            return {"notes": [], "lessons": []}
        try:
            raw = json.loads(self.file_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                # Tương thích ngược định dạng list cũ
                return {"notes": [str(x).strip() for x in raw if str(x).strip()], "lessons": []}
            if isinstance(raw, dict):
                return {
                    "notes": [str(x).strip() for x in (raw.get("notes") or []) if str(x).strip()],
                    "lessons": [str(x).strip() for x in (raw.get("lessons") or []) if str(x).strip()],
                }
        except Exception:
            pass
        return {"notes": [], "lessons": []}

    def _write_data(self, notes: list[str], lessons: list[str]) -> dict[str, list[str]]:
        def _dedup(items: list[str], cap: int) -> list[str]:
            out: list[str] = []
            seen: set[str] = set()
            for it in items:
                t = str(it).strip()
                if not t:
                    continue
                low = t.lower()
                if low not in seen:
                    seen.add(low)
                    out.append(t[:180])
            return out[-cap:]

        payload = {
            "notes": _dedup(notes, MAX_MEMORY_ITEMS),
            "lessons": _dedup(lessons, MAX_LESSON_ITEMS),
        }
        self.file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    # --- Hồ sơ cá nhân (Profile Notes) ---
    def list_notes(self) -> list[str]:
        with self._lock:
            return self._read_data()["notes"]

    def save_notes(self, notes: list[str]) -> list[str]:
        with self._lock:
            cur = self._read_data()
            return self._write_data(notes, cur["lessons"])["notes"]

    def add_note(self, note: str) -> list[str]:
        txt = note.strip()
        if not txt:
            return self.list_notes()
        with self._lock:
            cur = self._read_data()
            notes = cur["notes"]
            prefix = txt.split(":", 1)[0].strip().lower() + ":" if ":" in txt else ""
            if prefix and prefix in {"tên người dùng:", "học tập:", "công việc:"}:
                notes = [n for n in notes if not n.lower().startswith(prefix)]
            notes.append(txt)
            return self._write_data(notes, cur["lessons"])["notes"]

    def remove_note(self, index: int) -> list[str]:
        with self._lock:
            cur = self._read_data()
            notes = cur["notes"]
            if 0 <= index < len(notes):
                notes.pop(index)
                return self._write_data(notes, cur["lessons"])["notes"]
            return notes

    # --- Bài học kinh nghiệm & Thói quen (Learned Lessons) ---
    def list_lessons(self) -> list[str]:
        with self._lock:
            return self._read_data()["lessons"]

    def add_lesson(self, lesson: str) -> list[str]:
        txt = lesson.strip().rstrip(".")
        if not txt:
            return self.list_lessons()
        with self._lock:
            cur = self._read_data()
            lessons = cur["lessons"]
            lessons.append(txt)
            return self._write_data(cur["notes"], lessons)["lessons"]

    def remove_lesson(self, index: int) -> list[str]:
        with self._lock:
            cur = self._read_data()
            lessons = cur["lessons"]
            if 0 <= index < len(lessons):
                lessons.pop(index)
                return self._write_data(cur["notes"], lessons)["lessons"]
            return lessons

    def get_all(self) -> dict[str, list[str]]:
        with self._lock:
            return self._read_data()

    # --- Cơ chế tự học 2 tầng ---
    def auto_capture_from_message(self, user_message: str) -> list[str]:
        """Tầng 1: Bắt tức thì thông tin cá nhân & lời dặn trực tiếp bằng Python (0ms)."""
        text = user_message.strip()
        newly_learned: list[str] = []
        if not text:
            return newly_learned

        for pattern, template in _FACT_PATTERNS:
            m = pattern.search(text)
            if m and m.group(1).strip():
                item = template.format(m.group(1).strip())
                self.add_note(item)
                newly_learned.append(item)

        for l_pat in _DIRECT_LESSON_PATTERNS:
            m = l_pat.search(text)
            if m and m.group(0).strip():
                rule = f"Quy tắc người dùng dặn: {m.group(0).strip()}"
                self.add_lesson(rule)
                newly_learned.append(rule)
                break

        return newly_learned

    def should_trigger_reflection(self, user_message: str) -> bool:
        return bool(_FEEDBACK_CUE_RE.search(user_message))

    def reflect_in_background(self, user_message: str, prev_assistant_msg: str, llm_client: Any, role_cfg: Any) -> bool:
        """Tầng 2: Tự đúc kết bài học bằng LLM qua Idle Queue (chỉ chạy khi GPU rảnh, không tranh OLLAMA_NUM_PARALLEL=1)."""
        if not self.should_trigger_reflection(user_message):
            return False

        def _worker() -> None:
            try:
                prompt = (
                    f"Câu trả lời trước của AI (rút gọn): {prev_assistant_msg[:400]}\n\n"
                    f"Phản hồi/góp ý của người dùng: {user_message[:500]}"
                )
                resp = llm_client.chat(
                    messages=[
                        {"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    role_cfg=role_cfg,
                    json_schema=ReflectionOutcome.model_json_schema(),
                    tools=None,
                )
                raw = resp.get("message", {}).get("content", "{}")
                parsed = ReflectionOutcome.model_validate_json(raw)
                if parsed.should_learn and parsed.lesson.strip():
                    self.add_lesson(parsed.lesson.strip())
            except Exception:
                pass

        enqueue = getattr(llm_client, "enqueue_idle_task", None)
        if callable(enqueue):
            enqueue("memory_self_reflection", _worker)
        else:
            threading.Thread(target=_worker, daemon=True).start()
        return True

    def format_prompt_block(self) -> str:
        data = self.get_all()
        parts: list[str] = []
        if data["notes"]:
            parts.append("[Hồ sơ cá nhân của người dùng]:\n" + "\n".join(f"- {n}" for n in data["notes"]))
        if data["lessons"]:
            parts.append(
                "[BÀI HỌC & QUY TẮC ĐÃ HỌC (chỉ áp dụng khi đúng ngữ cảnh tương ứng; "
                "tuyệt đối KHÔNG ép quy tắc của tác vụ khác như YouTube/mốc thời gian vào câu chuyện phiếm)]:\n"
                + "\n".join(f"- {l}" for l in data["lessons"])
            )
        return "\n\n".join(parts)
