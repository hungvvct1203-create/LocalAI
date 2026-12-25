from __future__ import annotations

import copy
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any


def _derive_smart_title(first_message: str) -> str:
    txt = re.sub(r"\[Tệp đính kèm[^\]]*\]", "", first_message).strip()
    yt_match = re.search(r"(?:youtu\.be/|youtube\.com/(?:watch\?v=|shorts/|live/))([\w-]{8,15})", txt)
    no_url = re.sub(r"https?://\S+", "", txt).strip()
    if yt_match and not no_url:
        return f"Video YouTube ({yt_match.group(1)})"
    if yt_match and len(no_url) < 40:
        return f"{no_url.capitalize()} (YouTube)"
    cleaned = re.sub(r"\s+", " ", no_url or txt).strip(" -–—:;,.?!")
    if not cleaned:
        return "Cuộc trò chuyện mới"
    words = cleaned.split()
    title = " ".join(words[:8])
    if len(words) > 8:
        title += "…"
    return title[:56]


class ConversationStore:
    """Quản lý đa cuộc trò chuyện bền vững (New, Rename, Pin, Mark Unread, Copy, Fork, Split, Archive, Delete)."""

    def __init__(self, workspace_root: Path, legacy_history_jsonl: Path | None = None) -> None:
        self.file_path = (workspace_root / "conversations.json").resolve()
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = self._load_or_init(legacy_history_jsonl)

    def _load_or_init(self, legacy_jsonl: Path | None) -> dict[str, Any]:
        if self.file_path.exists():
            try:
                loaded = json.loads(self.file_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("conversations"), list):
                    if not loaded["conversations"]:
                        c = self._make_empty_conv()
                        loaded["conversations"] = [c]
                        loaded["active_id"] = c["id"]
                    return loaded
            except Exception:
                pass

        # Tự động di trú lịch sử cũ từ logs/chat_history.jsonl (nếu có) sang cuộc trò chuyện đầu tiên
        migrated_msgs: list[dict[str, Any]] = []
        if legacy_jsonl and legacy_jsonl.exists():
            try:
                for line in legacy_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    if entry.get("event") == "clear":
                        migrated_msgs.clear()
                    elif entry.get("event") == "turn":
                        now_ts = time.time()
                        migrated_msgs.append(
                            {
                                "id": uuid.uuid4().hex[:10],
                                "role": "user",
                                "content": str(entry.get("user", "")),
                                "timestamp": now_ts,
                            }
                        )
                        migrated_msgs.append(
                            {
                                "id": uuid.uuid4().hex[:10],
                                "role": "assistant",
                                "content": str(entry.get("assistant", "")),
                                "route": str(entry.get("route", "")),
                                "artifacts": [],
                                "timestamp": now_ts,
                            }
                        )
            except Exception:
                migrated_msgs = []

        first_conv = self._make_empty_conv()
        if migrated_msgs:
            first_conv["messages"] = migrated_msgs
            first_conv["title"] = _derive_smart_title(migrated_msgs[0]["content"])
            first_conv["auto_titled"] = True

        state = {"active_id": first_conv["id"], "conversations": [first_conv]}
        self._save_unlocked(state)
        return state

    @staticmethod
    def _make_empty_conv(title: str = "Cuộc trò chuyện mới") -> dict[str, Any]:
        now = time.time()
        return {
            "id": uuid.uuid4().hex[:12],
            "title": title,
            "auto_titled": False,
            "pinned": False,
            "unread": False,
            "archived": False,
            "forked_from": None,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }

    def _save_unlocked(self, data: dict[str, Any] | None = None) -> None:
        target = data if data is not None else self._data
        self.file_path.write_text(json.dumps(target, ensure_ascii=False, indent=2), encoding="utf-8")

    def _find_unlocked(self, conv_id: str) -> dict[str, Any] | None:
        for c in self._data["conversations"]:
            if c["id"] == conv_id:
                return c
        return None

    def list_summaries(self, include_archived: bool = False, search_query: str = "") -> dict[str, Any]:
        with self._lock:
            q = search_query.strip().lower()
            items: list[dict[str, Any]] = []
            archived_count = 0
            for c in self._data["conversations"]:
                if c.get("archived"):
                    archived_count += 1
                    if not include_archived:
                        continue
                if q:
                    in_title = q in c.get("title", "").lower()
                    in_msgs = any(q in m.get("content", "").lower() for m in c.get("messages", []))
                    if not (in_title or in_msgs):
                        continue
                items.append(
                    {
                        "id": c["id"],
                        "title": c["title"],
                        "pinned": bool(c.get("pinned")),
                        "unread": bool(c.get("unread")),
                        "archived": bool(c.get("archived")),
                        "forked_from": c.get("forked_from"),
                        "message_count": len(c.get("messages", [])),
                        "updated_at": c.get("updated_at", 0),
                    }
                )

            # Sắp xếp: Ghim lên đầu, sau đó mới nhất lên trước
            items.sort(key=lambda x: (0 if x["pinned"] else 1, -float(x["updated_at"])))
            return {
                "active_id": self._data.get("active_id"),
                "archived_count": archived_count,
                "conversations": items,
            }

    def get_conversation(self, conv_id: str | None = None, mark_read: bool = True) -> dict[str, Any]:
        with self._lock:
            cid = conv_id or self._data.get("active_id")
            conv = self._find_unlocked(cid) if cid else None
            if conv is None:
                if not self._data["conversations"]:
                    conv = self._make_empty_conv()
                    self._data["conversations"].append(conv)
                else:
                    conv = self._data["conversations"][0]
            self._data["active_id"] = conv["id"]
            if mark_read and conv.get("unread"):
                conv["unread"] = False
            self._save_unlocked()
            return copy.deepcopy(conv)

    def create_conversation(self, title: str = "Cuộc trò chuyện mới") -> dict[str, Any]:
        with self._lock:
            # Nếu cuộc trò chuyện đang mở hoàn toàn trống, tái sử dụng luôn cho gọn
            active = self._find_unlocked(self._data.get("active_id", ""))
            if active and not active.get("messages") and not active.get("archived"):
                return copy.deepcopy(active)
            conv = self._make_empty_conv(title=title)
            self._data["conversations"].insert(0, conv)
            self._data["active_id"] = conv["id"]
            self._save_unlocked()
            return copy.deepcopy(conv)

    def append_turn(
        self,
        conv_id: str,
        user_msg: str,
        assistant_msg: str,
        route: str = "chat",
        artifacts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            conv = self._find_unlocked(conv_id)
            if conv is None:
                conv = self._make_empty_conv()
                self._data["conversations"].insert(0, conv)
            now = time.time()
            conv["messages"].append(
                {
                    "id": uuid.uuid4().hex[:10],
                    "role": "user",
                    "content": user_msg,
                    "timestamp": now,
                }
            )
            conv["messages"].append(
                {
                    "id": uuid.uuid4().hex[:10],
                    "role": "assistant",
                    "content": assistant_msg,
                    "route": route,
                    "artifacts": artifacts or [],
                    "timestamp": now,
                }
            )
            if not conv.get("auto_titled") and conv.get("title") == "Cuộc trò chuyện mới":
                conv["title"] = _derive_smart_title(user_msg)
                conv["auto_titled"] = True
            conv["updated_at"] = now
            self._data["active_id"] = conv["id"]
            self._save_unlocked()
            return copy.deepcopy(conv)

    def get_turn_pairs(self, conv_id: str) -> list[tuple[str, str]]:
        with self._lock:
            conv = self._find_unlocked(conv_id)
            if not conv:
                return []
            msgs = conv.get("messages", [])
            pairs: list[tuple[str, str]] = []
            i = 0
            while i + 1 < len(msgs):
                if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                    pairs.append((msgs[i]["content"], msgs[i + 1]["content"]))
                    i += 2
                else:
                    i += 1
            return pairs

    def rename(self, conv_id: str, new_title: str) -> dict[str, Any] | None:
        cleaned = new_title.strip()
        if not cleaned:
            return None
        with self._lock:
            conv = self._find_unlocked(conv_id)
            if not conv:
                return None
            conv["title"] = cleaned[:80]
            conv["auto_titled"] = True
            conv["updated_at"] = time.time()
            self._save_unlocked()
            return copy.deepcopy(conv)

    def toggle_pin(self, conv_id: str) -> dict[str, Any] | None:
        with self._lock:
            conv = self._find_unlocked(conv_id)
            if not conv:
                return None
            conv["pinned"] = not bool(conv.get("pinned"))
            self._save_unlocked()
            return copy.deepcopy(conv)

    def toggle_unread(self, conv_id: str) -> dict[str, Any] | None:
        with self._lock:
            conv = self._find_unlocked(conv_id)
            if not conv:
                return None
            conv["unread"] = not bool(conv.get("unread"))
            self._save_unlocked()
            return copy.deepcopy(conv)

    def toggle_archive(self, conv_id: str) -> dict[str, Any] | None:
        with self._lock:
            conv = self._find_unlocked(conv_id)
            if not conv:
                return None
            conv["archived"] = not bool(conv.get("archived"))
            if conv["archived"] and self._data.get("active_id") == conv_id:
                visible = [c for c in self._data["conversations"] if not c.get("archived")]
                if visible:
                    self._data["active_id"] = visible[0]["id"]
                else:
                    fresh = self._make_empty_conv()
                    self._data["conversations"].insert(0, fresh)
                    self._data["active_id"] = fresh["id"]
            self._save_unlocked()
            return copy.deepcopy(conv)

    def fork(self, conv_id: str, up_to_msg_index: int | None = None) -> dict[str, Any] | None:
        """Tách nhánh hội thoại (Fork) giữ nguyên lịch sử gốc — giống tính năng Fork trên Antigravity."""
        with self._lock:
            src = self._find_unlocked(conv_id)
            if not src:
                return None
            now = time.time()
            msgs = copy.deepcopy(src.get("messages", []))
            if up_to_msg_index is not None and 0 <= up_to_msg_index < len(msgs):
                msgs = msgs[: up_to_msg_index + 1]
            forked = {
                "id": uuid.uuid4().hex[:12],
                "title": f"{src['title']} (Nhánh)"[:80],
                "auto_titled": True,
                "pinned": False,
                "unread": False,
                "archived": False,
                "forked_from": src["id"],
                "created_at": now,
                "updated_at": now,
                "messages": msgs,
            }
            self._data["conversations"].insert(0, forked)
            self._data["active_id"] = forked["id"]
            self._save_unlocked()
            return copy.deepcopy(forked)

    def split(self, conv_id: str, split_msg_index: int | None = None) -> dict[str, Any] | None:
        """Tách đôi cuộc trò chuyện (Split): chuyển lượt trao đổi cuối (hoặc từ vị trí chọn) sang hội thoại riêng."""
        with self._lock:
            src = self._find_unlocked(conv_id)
            if not src:
                return None
            msgs = src.get("messages", [])
            if len(msgs) <= 2:
                # Nếu chỉ có <= 1 lượt trao đổi thì hành xử như tạo bản sao tách riêng
                tail = copy.deepcopy(msgs)
            else:
                cut = split_msg_index if (split_msg_index is not None and 0 < split_msg_index < len(msgs)) else max(2, len(msgs) - 2)
                tail = copy.deepcopy(msgs[cut:])
                src["messages"] = msgs[:cut]
                src["updated_at"] = time.time()

            first_user = next((m["content"] for m in tail if m.get("role") == "user"), src["title"])
            now = time.time()
            new_conv = {
                "id": uuid.uuid4().hex[:12],
                "title": f"{_derive_smart_title(first_user)} (Tách)"[:80],
                "auto_titled": True,
                "pinned": False,
                "unread": False,
                "archived": False,
                "forked_from": src["id"],
                "created_at": now,
                "updated_at": now,
                "messages": tail,
            }
            self._data["conversations"].insert(0, new_conv)
            self._data["active_id"] = new_conv["id"]
            self._save_unlocked()
            return copy.deepcopy(new_conv)

    def delete(self, conv_id: str) -> dict[str, Any]:
        with self._lock:
            self._data["conversations"] = [c for c in self._data["conversations"] if c["id"] != conv_id]
            if not self._data["conversations"]:
                fresh = self._make_empty_conv()
                self._data["conversations"].append(fresh)
                self._data["active_id"] = fresh["id"]
            elif self._data.get("active_id") == conv_id:
                visible = [c for c in self._data["conversations"] if not c.get("archived")]
                self._data["active_id"] = (visible[0] if visible else self._data["conversations"][0])["id"]
            active_conv = self._find_unlocked(self._data["active_id"])
            if active_conv is None:
                active_conv = self._data["conversations"][0]
                self._data["active_id"] = active_conv["id"]
            if active_conv.get("unread"):
                active_conv["unread"] = False
            self._save_unlocked()
            return copy.deepcopy(active_conv)

    def export_markdown(self, conv_id: str) -> str:
        with self._lock:
            conv = self._find_unlocked(conv_id)
            if not conv:
                return ""
            lines = [f"# {conv['title']}\n"]
            for m in conv.get("messages", []):
                speaker = "Bạn" if m.get("role") == "user" else "LocalAI"
                lines.append(f"### {speaker}\n{m.get('content', '')}\n")
            return "\n".join(lines).strip()

    def export_text(self, conv_id: str) -> str:
        with self._lock:
            conv = self._find_unlocked(conv_id)
            if not conv:
                return ""
            lines = [conv["title"], "=" * max(12, len(conv["title"])), ""]
            for m in conv.get("messages", []):
                speaker = "Bạn" if m.get("role") == "user" else "LocalAI"
                lines.append(f"[{speaker}]")
                lines.append(str(m.get("content", "")))
                lines.append("")
            return "\n".join(lines).strip()

    def export_json(self, conv_id: str) -> dict[str, Any] | None:
        with self._lock:
            conv = self._find_unlocked(conv_id)
            if not conv:
                return None
            return copy.deepcopy(conv)
