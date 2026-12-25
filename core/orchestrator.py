from __future__ import annotations

import contextlib
import datetime
import json
import re
from pathlib import Path
from typing import Any, Callable

from config.settings import get_role_config, with_thinking_override
from core.conversations import ConversationStore
from core.gatekeeper import (
    AGENT_TO_CREW,
    LEGACY_AGENT_ALIASES,
    GatekeeperAgent,
    GatekeeperDecision,
    normalize_vietnamese_typos,
)
from core.guardrails import PermissionGuardrails, UserCancelledError
from core.handoff import HandoffManager
from core.llm_client import EventCallback, OllamaClient, StreamCancelledError
from core.memory import UserMemoryStore
from core.rag import LocalKnowledgeRAG
from core.tools import ToolRegistry
from crews.base import RoleAgent
from crews.crew1_sysadmin import SysAdminCrew
from crews.crew2_dev import DevCrew
from crews.crew3_research import ResearchDataCrew
from crews.crew4_study import StudyContentCrew

CHAT_ASSISTANT_SYSTEM_PROMPT = """Bạn là trợ lý AI cá nhân thân thiện, thông minh và tự nhiên chạy cục bộ trên máy Windows của người dùng (D:\\LocalAI).
Phong cách trả lời linh hoạt theo đúng giọng điệu người dùng:
- Khi người dùng tán gẫu, đùa vui hoặc hỏi bâng quơ (ví dụ khen/chế ngoại hình, tâm sự ngắn): trả lời ngắn gọn, dí dỏm, thoải mái như bạn bè — TUYỆT ĐỐI KHÔNG lên lớp, KHÔNG phân tích dài dòng kiểu sách giáo khoa hay máy móc.
- Khi người dùng hỏi kỹ thuật/công việc: đi thẳng vào bản chất, rõ ràng, thực tế, gãy gọn và có ví dụ cụ thể.
- Giao tiếp tiếng Việt tự nhiên; xưng hô khớp với người dùng.
- Hồ sơ ghi nhớ và quy tắc/bài học đã học CHỈ áp dụng khi đúng tình huống tương ứng (ví dụ: quy tắc mốc thời gian [MM:SS] chỉ dùng khi tóm tắt video YouTube, tuyệt đối không gắn vào chuyện phiếm).
- Khi dùng thông tin từ Kho tri thức cá nhân, ghi chú nhẹ tên tệp nguồn. Nếu thiếu dữ liệu thời gian thực thì nói thẳng thay vì đoán mò."""

TITLE_GENERATOR_SYSTEM_PROMPT = (
    "Đặt 1 tiêu đề tiếng Việt thật ngắn gọn (tối đa 7 từ, không dấu ngoặc kép, không dấu chấm cuối) "
    "tóm tắt chủ đề cuộc trò chuyện sau. Chỉ trả về đúng tiêu đề."
)


class MultiAgentOrchestrator:
    """Điều phối v3.5: 4 Agent đơn tinh gọn + Semantic Router CPU + Static Prefix Caching + Observation Masking + Idle Queue."""

    def __init__(
        self,
        llm_client: OllamaClient | None = None,
        guardrails: PermissionGuardrails | None = None,
        confirm_callback: Callable[[str], str] | None = None,
        strict_brief: bool = False,
        persist_history: bool | None = None,
        enable_dense_rag: bool | None = None,
    ) -> None:
        self.llm = llm_client or OllamaClient()
        self.guardrails = guardrails or PermissionGuardrails()
        self.handoff = HandoffManager(self.guardrails)
        self.memory = UserMemoryStore(self.guardrails.workspace_root)
        self.confirm_callback = confirm_callback
        self.strict_brief = strict_brief or (confirm_callback is not None)
        self.chat_role_cfg = get_role_config("chat", model_name=self.llm.model)
        self.reflect_role_cfg = get_role_config("gatekeeper", model_name=self.llm.model)

        self._history_file: Path = self.guardrails.logs_root / "chat_history.jsonl"
        self._persist = (confirm_callback is None) if persist_history is None else persist_history
        use_dense = self._persist if enable_dense_rag is None else enable_dense_rag
        self.rag = LocalKnowledgeRAG(self.guardrails.project_root, enable_dense=use_dense)
        self.gatekeeper = GatekeeperAgent(
            self.llm,
            workspace_root=self.guardrails.workspace_root,
            embedder_provider=(self.rag._get_embedder if use_dense else None),
            enable_semantic_router=use_dense,
        )
        self.tools = ToolRegistry(self.guardrails, self.handoff, rag=self.rag)
        self.conversations = ConversationStore(
            self.guardrails.workspace_root,
            legacy_history_jsonl=self._history_file if self._persist else None,
        )

        # 4 Agent đơn tinh gọn (SysAdmin, Dev, Research, Study)
        self.crews = {
            1: SysAdminCrew(self.llm, self.tools),
            2: DevCrew(self.llm, self.tools),
            3: ResearchDataCrew(self.llm, self.tools),
            4: StudyContentCrew(self.llm, self.tools),
        }
        self._history: list[tuple[str, str]] = []
        self._pending_clarification: str = ""
        if self._persist:
            active_conv = self.conversations.get_conversation()
            self._history = self.conversations.get_turn_pairs(active_conv["id"])[-12:]

    def _foreground_guard(self) -> contextlib.AbstractContextManager[Any]:
        fg = getattr(self.llm, "foreground_session", None)
        if callable(fg) and isinstance(self.llm, OllamaClient):
            return fg()
        return contextlib.nullcontext()

    def _schedule_auto_title(self, conversation_id: str | None, user_msg: str, assistant_msg: str) -> None:
        """Đưa tác vụ đặt tiêu đề hội thoại vào Idle Queue để không tranh GPU khi OLLAMA_NUM_PARALLEL=1."""
        if not self._persist or not conversation_id or not isinstance(self.llm, OllamaClient):
            return
        conv = self.conversations.get_conversation(conversation_id)
        if not conv:
            return
        # Chỉ đặt tiêu đề tự động ở lượt đầu tiên khi hội thoại chưa có tiêu đề riêng
        msg_count = len(conv.get("messages") or [])
        if msg_count > 2:
            return

        def _title_worker() -> None:
            try:
                resp = self.llm.chat(
                    messages=[
                        {"role": "system", "content": TITLE_GENERATOR_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Người dùng: {user_msg[:300]}\nTrợ lý: {assistant_msg[:300]}",
                        },
                    ],
                    role_cfg=self.reflect_role_cfg,
                    tools=None,
                )
                title = (resp.get("message", {}).get("content") or "").strip().strip('"\'.')
                if title:
                    self.conversations.rename(conversation_id, title[:60])
            except Exception:
                pass

        self.llm.enqueue_idle_task("auto_title_conversation", _title_worker)

    def _append_history_log(self, event: str, payload: dict[str, Any]) -> None:
        if not self._persist:
            return
        record = {
            "timestamp": datetime.datetime.now().isoformat(),
            "event": event,
            **payload,
        }
        try:
            with self._history_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def get_history(self, conversation_id: str | None = None) -> list[dict[str, str]]:
        if self._persist:
            conv = self.conversations.get_conversation(conversation_id)
            pairs = self.conversations.get_turn_pairs(conv["id"])
            return [{"user": u, "assistant": a} for u, a in pairs]
        return [{"user": u, "assistant": a} for u, a in self._history]

    def clear_history(self) -> None:
        self._history.clear()
        self._pending_clarification = ""
        if self._persist:
            self.conversations.create_conversation()
        self._append_history_log("clear", {})

    def get_direct_agent(self, agent_id: str) -> RoleAgent:
        key = agent_id.strip().lower()
        if key in AGENT_TO_CREW:
            return self.crews[AGENT_TO_CREW[key]].get_agent(key)
        upper = agent_id.strip().upper()
        if upper in LEGACY_AGENT_ALIASES:
            mapped = LEGACY_AGENT_ALIASES[upper]
            return self.crews[AGENT_TO_CREW[mapped]].get_agent(mapped)
        crew_num = int(agent_id[0])
        return self.crews[crew_num].get_agent(agent_id)

    def _snapshot_sandbox_mtimes(self) -> dict[str, float]:
        snap: dict[str, float] = {}
        if not self.guardrails.sandbox_root.exists():
            return snap
        for p in self.guardrails.sandbox_root.rglob("*"):
            if p.is_file() and p.name != ".gitkeep":
                rel = p.relative_to(self.guardrails.sandbox_root).as_posix()
                try:
                    snap[rel] = p.stat().st_mtime
                except OSError:
                    pass
        return snap

    def _detect_modified_files(self, before: dict[str, float]) -> list[dict[str, Any]]:
        changed: list[dict[str, Any]] = []
        if not self.guardrails.sandbox_root.exists():
            return changed
        for p in self.guardrails.sandbox_root.rglob("*"):
            if not p.is_file() or p.name == ".gitkeep":
                continue
            rel = p.relative_to(self.guardrails.sandbox_root).as_posix()
            try:
                st = p.stat()
            except OSError:
                continue
            if rel not in before or st.st_mtime > before[rel] + 1e-6:
                ext = p.suffix.lower()
                changed.append(
                    {
                        "name": p.name,
                        "rel_path": rel,
                        "size_kb": round(st.st_size / 1024, 1),
                        "is_image": ext in {".png", ".jpg", ".jpeg", ".svg", ".webp"},
                    }
                )
        return changed

    def _turns_for_conv(self, conversation_id: str | None) -> list[tuple[str, str]]:
        if self._persist and conversation_id:
            return self.conversations.get_turn_pairs(conversation_id)
        return self._history

    def _format_recent_history(self, turns: list[tuple[str, str]], max_turns: int = 5) -> str:
        if not turns and not self._pending_clarification:
            return ""
        lines: list[str] = []
        for u_msg, a_msg in turns[-max_turns:]:
            lines.append(f"Người dùng: {u_msg[:400]}\nTrợ lý: {a_msg[:500]}")
        if self._pending_clarification:
            lines.append(self._pending_clarification)
        return "\n---\n".join(lines)

    def _remember(
        self,
        user_msg: str,
        assistant_msg: str,
        route_info: str = "chat",
        conversation_id: str | None = None,
        artifacts: list[dict[str, Any]] | None = None,
    ) -> str:
        self._history.append((user_msg, assistant_msg))
        if len(self._history) > 12:
            self._history = self._history[-12:]

        cid = conversation_id
        if self._persist:
            cid = conversation_id or self.conversations.get_conversation()["id"]
            self.conversations.append_turn(
                conv_id=cid,
                user_msg=user_msg,
                assistant_msg=assistant_msg,
                route=route_info,
                artifacts=artifacts,
            )
            self._history = self.conversations.get_turn_pairs(cid)[-12:]
            self._schedule_auto_title(cid, user_msg, assistant_msg)

        self._append_history_log(
            "turn",
            {"route": route_info, "user": user_msg, "assistant": assistant_msg},
        )
        return assistant_msg

    def _run_natural_chat(
        self,
        user_request: str,
        turns: list[tuple[str, str]],
        rag_block: str = "",
        on_event: EventCallback | None = None,
        conversation_id: str | None = None,
        raw_display_user: str | None = None,
        deep_think: bool | None = None,
    ) -> str:
        # Static Prefix Caching: cố định hoàn toàn system prompt ở đầu để Ollama tái sử dụng KV Cache.
        # Đẩy toàn bộ dữ liệu động (ngày giờ Windows, bộ nhớ người dùng, kết quả RAG) xuống tin nhắn user cuối.
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M (%A)")
        mem_block = self.memory.format_prompt_block()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": CHAT_ASSISTANT_SYSTEM_PROMPT},
        ]
        for u_msg, a_msg in turns[-6:]:
            messages.append({"role": "user", "content": u_msg[:800]})
            messages.append({"role": "assistant", "content": a_msg[:1200]})

        dynamic_parts = [f"[Thời gian hiện tại trên máy: {now_str}]"]
        if mem_block:
            dynamic_parts.append(mem_block)
        if rag_block:
            dynamic_parts.append(rag_block)
        dynamic_parts.append(user_request)
        messages.append({"role": "user", "content": "\n\n".join(dynamic_parts)})

        role_cfg = (
            with_thinking_override(self.chat_role_cfg, deep_think, model_name=self.llm.model)
            if deep_think is not None
            else self.chat_role_cfg
        )

        if on_event is not None:
            resp = self.llm.chat_stream(
                messages=messages,
                role_cfg=role_cfg,
                tools=None,
                on_event=on_event,
                emit_tokens=True,
            )
        else:
            resp = self.llm.chat(messages=messages, role_cfg=role_cfg, tools=None)
        reply = (resp.get("message", {}).get("content") or "").strip()
        return self._remember(
            raw_display_user or user_request,
            reply,
            route_info="chat",
            conversation_id=conversation_id,
        )

    _RAG_HINT_RE = re.compile(
        r"(tài liệu|kho tri thức|tri thức|rag|ghi chú|báo cáo|quy định|hướng dẫn|hợp đồng|"
        r"giáo trình|đồ án|nội bộ|đã nạp|đã học|trong kho|theo tài liệu|theo file|tệp|\.pdf|\.docx|\.xlsx|\.md|\.csv)",
        re.IGNORECASE,
    )
    _CASUAL_CHAT_RE = re.compile(
        r"^(?:xin\s+)?(?:chào|hello|hi|hey|alo|cảm ơn|cam on|thanks|thank you|ok|okay|ừ|uh|tạm biệt|bye|good\s+\w+)"
        r"(?:\s+(?:bạn|em|anh|chị|ai|nhé|nha|ạ|ơi|nhiều|rất nhiều|bạn nhé|trợ lý)){0,4}[!.?\s]*$",
        re.IGNORECASE,
    )
    _WINDOWS_CMD_RE = re.compile(
        r"^(?:hãy\s+)?(?:mở|bật|tắt|đóng|khởi động lại|restart|shutdown|sleep|tăng âm|giảm âm|chụp màn hình|"
        r"kiểm tra\s+(?:pin|ram|cpu|ổ cứng|mạng|wifi|dung lượng)|cài\s+(?:phần mềm|app|winget)|gỡ\s+cài)\b",
        re.IGNORECASE,
    )

    def _should_use_rag(self, user_request: str, decision: GatekeeperDecision) -> bool:
        """Chỉ truy xuất RAG khi câu hỏi thực sự cần kho tri thức; bỏ qua chat thường & lệnh Windows."""
        if not self.rag.list_documents():
            return False

        text = user_request.strip()
        if not text:
            return False

        explicit_rag = bool(self._RAG_HINT_RE.search(text))
        if not explicit_rag:
            if decision.direct_agent_id in {"sysadmin", "1A", "1B"} or decision.target_crews == [1]:
                return False
            if self._WINDOWS_CMD_RE.match(text):
                return False
            if self._CASUAL_CHAT_RE.match(text):
                return False

        if explicit_rag:
            return True

        words = text.split()
        if decision.execution_mode == "chat":
            if len(words) < 5 and "?" not in text:
                return False
            return True

        if any(c in (2, 3, 4) for c in decision.target_crews):
            return True
        if decision.direct_agent_id in {"dev", "research", "study"}:
            return True
        if decision.direct_agent_id and decision.direct_agent_id[0] in {"2", "3", "4"}:
            return True
        return False

    @staticmethod
    def _build_route_event(mode: str, label: str, decision: GatekeeperDecision) -> dict[str, Any]:
        ev: dict[str, Any] = {
            "type": "route",
            "mode": mode,
            "label": label,
            "routed_by": getattr(decision, "routed_by", "unknown"),
        }
        score = getattr(decision, "router_score", None)
        if score is None:
            score = getattr(decision, "score", None)
        margin = getattr(decision, "router_margin", None)
        if margin is None:
            margin = getattr(decision, "margin", None)
        if score is not None:
            ev["router_score"] = score
        if margin is not None:
            ev["router_margin"] = margin
        return ev

    def handle_request(
        self,
        user_request: str,
        conversation_context: str = "",
        on_event: EventCallback | None = None,
        conversation_id: str | None = None,
        deep_think: bool | None = None,
    ) -> str:
        raw_user_request = user_request
        user_request = normalize_vietnamese_typos(user_request)

        active_cid = conversation_id
        if self._persist and not active_cid:
            active_cid = self.conversations.get_conversation()["id"]
        turns = self._turns_for_conv(active_cid)

        # Khóa phiên foreground để Idle Queue (Self-Reflection, đặt tiêu đề) chỉ chạy sau khi trả lời xong
        with self._foreground_guard():
            # 1. Tự học tức thì từ câu nói của người dùng + đưa Self-Reflection vào Idle Queue nếu có lời sửa sai
            if self._persist:
                newly_learned = self.memory.auto_capture_from_message(raw_user_request)
                if newly_learned and on_event:
                    on_event({"type": "learned", "items": newly_learned})
                if not newly_learned:
                    prev_ai = turns[-1][1] if turns else ""
                    self.memory.reflect_in_background(
                        raw_user_request,
                        prev_ai,
                        self.llm,
                        self.reflect_role_cfg,
                    )

            if on_event:
                on_event({"type": "status", "text": "Đang phân tích yêu cầu..."})

            effective_ctx = (conversation_context or self._format_recent_history(turns)).strip()
            decision = self.gatekeeper.analyze(user_request, conversation_context=effective_ctx)

            if not decision.is_clear:
                questions_text = self.gatekeeper.render_clarifying_questions(decision)
                self._pending_clarification = (
                    f"Yêu cầu đang chờ làm rõ: {user_request}\nTrợ lý vừa hỏi: {questions_text}"
                )
                self._append_history_log(
                    "clarify",
                    {"user": user_request, "questions": decision.clarifying_questions},
                )
                if on_event:
                    on_event({"type": "token_delta", "text": questions_text})
                return questions_text

            had_pending = self._pending_clarification
            self._pending_clarification = ""

            # 2. Chỉ truy xuất Kho tri thức (Local Hybrid RAG - 0 VRAM) khi thực sự cần thiết
            rag_block = ""
            if self._should_use_rag(user_request, decision):
                rag_block = self.rag.format_rag_context(user_request, top_k=3)
                if rag_block and on_event:
                    on_event(
                        {
                            "type": "tool_start",
                            "tool": "knowledge_rag",
                            "label": "Đã đối chiếu Kho tri thức cá nhân (RAG)",
                        }
                    )

            if decision.execution_mode == "chat" and not self.strict_brief:
                if on_event:
                    on_event(self._build_route_event("chat", "Trò chuyện trực tiếp", decision))
                return self._run_natural_chat(
                    user_request,
                    turns=turns,
                    rag_block=rag_block,
                    on_event=on_event,
                    conversation_id=active_cid,
                    raw_display_user=raw_user_request,
                    deep_think=deep_think,
                )

            if self.strict_brief:
                cb = self.confirm_callback or self._default_confirm
                brief_box = self.gatekeeper.render_action_brief(decision)
                reply = cb(brief_box).strip()
                if reply.upper() in {"N", "NO", "HUY", "HỦY"}:
                    return "Đã hủy thực thi theo yêu cầu của bạn."
                if reply.upper() not in {"", "Y", "YES", "OK"}:
                    updated_context = f"{effective_ctx}\nYêu cầu trước: {user_request}\nSửa ý: {reply}".strip()
                    return self.handle_request(
                        reply,
                        conversation_context=updated_context,
                        on_event=on_event,
                        conversation_id=active_cid,
                        deep_think=deep_think,
                    )

            mem_block = self.memory.format_prompt_block()
            dynamic_parts = [p for p in (mem_block, rag_block) if p]
            dynamic_context = "\n\n".join(dynamic_parts)

            full_task = user_request
            if had_pending:
                full_task = f"{had_pending}\nThông tin người dùng bổ sung: {user_request}"
            elif turns:
                recent = self._format_recent_history(turns, max_turns=3)
                full_task = f"Ngữ cảnh hội thoại gần đây:\n{recent}\n\nYêu cầu hiện tại:\n{user_request}"

            route_label = (
                f"direct:{decision.direct_agent_id}"
                if decision.execution_mode == "direct"
                else f"{decision.execution_mode}:{decision.target_crews}"
            )
            if on_event:
                on_event(self._build_route_event(decision.execution_mode, route_label, decision))

            before_files = self._snapshot_sandbox_mtimes()
            try:
                answer = self.execute_decision(
                    decision,
                    full_task,
                    on_event=on_event,
                    deep_think=deep_think,
                    dynamic_context=dynamic_context,
                )
            except StreamCancelledError:
                # Hủy stream do bấm Dừng / ngắt kết nối -> thoát thẳng lên web_ui, không lưu lịch sử rác
                raise
            except UserCancelledError:
                answer = "Đã bỏ qua thao tác theo lựa chọn của bạn."
                if on_event:
                    on_event({"type": "token_delta", "text": answer})
            except PermissionError as exc:
                answer = f"Đã chặn thao tác không an toàn: {exc}"
                if on_event:
                    on_event({"type": "token_delta", "text": answer})

            new_files = self._detect_modified_files(before_files)
            if new_files and on_event:
                on_event({"type": "artifacts", "files": new_files})

            return self._remember(
                raw_user_request,
                answer,
                route_info=route_label,
                conversation_id=active_cid,
                artifacts=new_files,
            )

    def _override_crew_thinking(self, crew_ids: list[int], enabled: bool) -> list[tuple[RoleAgent, Any]]:
        """Tạm ghi đè role_cfg của agent trong tổ khi người dùng bật công tắc Thinking."""
        saved: list[tuple[RoleAgent, Any]] = []
        for cid in crew_ids:
            crew = self.crews.get(cid)
            if crew is None:
                continue
            for val in vars(crew).values():
                if isinstance(val, RoleAgent):
                    saved.append((val, val.role_cfg))
                    val.role_cfg = with_thinking_override(val.role_cfg, enabled, model_name=self.llm.model)
        return saved

    @staticmethod
    def _restore_role_configs(saved: list[tuple[RoleAgent, Any]]) -> None:
        for agent, old_cfg in saved:
            agent.role_cfg = old_cfg

    def execute_decision(
        self,
        decision: GatekeeperDecision,
        user_request: str,
        on_event: EventCallback | None = None,
        deep_think: bool | None = None,
        dynamic_context: str = "",
    ) -> str:
        if decision.execution_mode == "chat":
            return self._run_natural_chat(
                user_request,
                turns=self._history,
                on_event=on_event,
                deep_think=deep_think,
            )

        if decision.execution_mode == "direct":
            agent_id = decision.direct_agent_id or "dev"
            agent = self.get_direct_agent(agent_id)
            if on_event:
                on_event({"type": "status", "text": f"Chuyên gia {agent.role_cfg.name} đang xử lý..."})
            old_cfg = agent.role_cfg
            if deep_think is not None:
                agent.role_cfg = with_thinking_override(old_cfg, deep_think, model_name=self.llm.model)
            try:
                exclude = {"write_handoff_brief"} if agent.role_id == "research" else None
                out = agent.run(
                    user_request,
                    on_event=on_event,
                    emit_tokens=True,
                    dynamic_context=dynamic_context,
                    exclude_tools=exclude,
                )
            finally:
                if deep_think is not None:
                    agent.role_cfg = old_cfg
            if self.strict_brief:
                return f"### [Fast Path — {out.role_id} {out.role_name}]\n{out.content}"
            return out.content

        if decision.execution_mode == "single_crew":
            if not decision.target_crews:
                raise ValueError("Chế độ single_crew cần ít nhất 1 mã tổ trong target_crews.")
            crew_id = decision.target_crews[0]
            saved = self._override_crew_thinking([crew_id], deep_think) if deep_think is not None else []
            try:
                return self.crews[crew_id].run(
                    user_request,
                    on_event=on_event,
                    dynamic_context=dynamic_context,
                )
            finally:
                self._restore_role_configs(saved)

        if decision.execution_mode == "chain":
            if not decision.target_crews:
                raise ValueError("Chế độ chain cần danh sách mã tổ trong target_crews.")
            self.handoff.clear()
            last_res = ""
            total = len(decision.target_crews)
            saved = self._override_crew_thinking(decision.target_crews, deep_think) if deep_think is not None else []
            try:
                for idx, crew_id in enumerate(decision.target_crews):
                    is_intermediate = idx < total - 1
                    handoff_ctx = self.handoff.format_prompt_context() if idx > 0 else ""
                    crew = self.crews[crew_id]
                    if crew_id == 3:
                        res = crew.run(
                            user_request,
                            handoff_context=handoff_ctx,
                            is_chain_step=is_intermediate,
                            on_event=on_event,
                            dynamic_context=dynamic_context,
                        )
                    else:
                        res = crew.run(
                            user_request,
                            handoff_context=handoff_ctx,
                            on_event=on_event,
                            dynamic_context=dynamic_context,
                        )
                    if is_intermediate and not self.handoff.brief_path.exists():
                        self.handoff.write_brief(res, strict=False)
                    last_res = res
                return last_res
            finally:
                self._restore_role_configs(saved)

        raise ValueError(f"Chế độ không hỗ trợ: {decision.execution_mode}")

    @staticmethod
    def _default_confirm(brief_box: str) -> str:
        print("\n" + brief_box)
        return input("Lựa chọn của bạn [Enter/Y để chạy, N để hủy, hoặc gõ thêm để sửa ý]: ")
