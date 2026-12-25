from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from config.settings import get_role_config, verify_ollama_env
from core.gatekeeper import GatekeeperAgent, GatekeeperDecision
from core.guardrails import PermissionGuardrails, RiskLevel
from core.handoff import MAX_BRIEF_WORDS, HandoffManager
from core.llm_client import OllamaClient
from core.orchestrator import MultiAgentOrchestrator
from core.tools import MAX_TOOLS_PER_AGENT, ROLE_TOOL_MATRIX, ToolRegistry
from crews.crew2_dev import DevCrew, MAX_QA_ROUNDS


@pytest.fixture()
def guardrails(tmp_path: Path) -> PermissionGuardrails:
    return PermissionGuardrails(project_root=tmp_path, approval_callback=lambda _: True)


def test_ollama_env_4_required_vars() -> None:
    status = verify_ollama_env()
    assert len(status) == 4
    for key, (_, ok) in status.items():
        assert ok, f"Biến {key} chưa khớp cấu hình chống tràn 16GB VRAM"


def test_role_inference_matrix_qwen3_vs_qwen25() -> None:
    gk = get_role_config("gatekeeper", model_name="qwen3:14b")
    assert gk.thinking is False and gk.temperature == 0.2
    assert gk.top_p == 0.80 and gk.top_k == 20 and gk.presence_penalty == 1.0

    chat = get_role_config("chat", model_name="qwen3:14b")
    assert chat.thinking is False and chat.temperature == 0.7
    assert chat.top_p == 0.80 and chat.top_k == 20 and chat.presence_penalty == 1.5

    for rid in ("sysadmin", "research", "study", "1A", "3A", "4A"):
        cfg = get_role_config(rid, model_name="qwen3:14b")
        assert cfg.thinking is False and cfg.temperature == 0.7

    dev = get_role_config("dev", model_name="qwen3:14b")
    assert dev.thinking is True and dev.temperature == 0.6
    assert dev.top_p == 0.95 and dev.top_k == 20 and dev.presence_penalty == 1.5

    dev_25 = get_role_config("dev", model_name="qwen2.5:14b")
    assert dev_25.thinking is False and dev_25.temperature <= 0.2


def test_path_traversal_and_sensitive_read_blocked(guardrails: PermissionGuardrails) -> None:
    safe = guardrails.assert_in_sandbox("subdir/test.py")
    assert safe.is_relative_to(guardrails.sandbox_root)

    with pytest.raises(PermissionError):
        guardrails.assert_in_sandbox("../../escape.txt")

    with pytest.raises(PermissionError):
        guardrails.assert_in_sandbox("C:/Windows/System32/cmd.exe")

    # Không cho phép agent đọc trộm config/ollama.env hoặc logs/ ngoài workspace/
    cfg_dir = guardrails.project_root / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    secret_env = cfg_dir / "ollama.env"
    secret_env.write_text("SECRET=1", encoding="utf-8")
    with pytest.raises(PermissionError):
        guardrails.assert_readable_path("config/ollama.env")


def test_command_classification_green_yellow_red(guardrails: PermissionGuardrails) -> None:
    assert guardrails.classify_command("pytest -q") == RiskLevel.GREEN
    assert guardrails.classify_command("git status") == RiskLevel.GREEN
    assert guardrails.classify_command("winget install Git.Git") == RiskLevel.YELLOW
    assert guardrails.classify_command("pytest && whoami") == RiskLevel.YELLOW
    assert guardrails.classify_command("reg delete HKLM\\Software\\Test") == RiskLevel.RED
    assert guardrails.classify_command("netsh advfirewall set allprofiles state off") == RiskLevel.RED
    assert guardrails.classify_command("rd /s /q C:\\Users\\Public") == RiskLevel.RED
    assert guardrails.classify_command("Remove-Item D:\\OtherFolder -Force -Recurse") == RiskLevel.RED


def test_env_stripping_removes_secrets(guardrails: PermissionGuardrails) -> None:
    fake_env = {
        "PATH": "C:\\Windows",
        "TELEGRAM_BOT_TOKEN": "123456:secret",
        "GOOGLE_API_KEY": "AIzaSySecret",
        "MY_APP_MODE": "test",
    }
    clean = guardrails.build_sanitized_env(fake_env)
    assert "PATH" in clean
    assert "MY_APP_MODE" in clean
    assert "TELEGRAM_BOT_TOKEN" not in clean
    assert "GOOGLE_API_KEY" not in clean


def test_hard_truncation_keeps_errors_and_tail(guardrails: PermissionGuardrails) -> None:
    lines = [f"normal line {i}" for i in range(1, 201)]
    lines[10] = "ValueError: something broke at line 11"
    truncated = guardrails.truncate_terminal_output("\n".join(lines))
    assert "ValueError: something broke at line 11" in truncated
    assert "normal line 200" in truncated
    assert len(truncated.splitlines()) < 110


def test_paginated_and_keyword_file_reader(guardrails: PermissionGuardrails) -> None:
    sample = guardrails.sandbox_root / "big.txt"
    rows = [f"row {i}" for i in range(1, 501)]
    rows[349] = "## Chương 5: Phân tích doanh thu quý 4"
    sample.write_text("\n".join(rows), encoding="utf-8")

    out = guardrails.read_file_paginated(sample, start_line=1, end_line=400)
    assert "Hiển thị dòng 1-200 / tổng 500 dòng" in out

    kw_out = guardrails.read_file_paginated(sample, keyword="Chương 5")
    assert "350: ## Chương 5: Phân tích doanh thu quý 4" in kw_out


def test_code_level_auto_git_snapshot_on_overwrite(guardrails: PermissionGuardrails) -> None:
    repo = guardrails.sandbox_root / "my_repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@local.ai"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "LocalAI"], cwd=str(repo), check=True)

    app_py = repo / "app.py"
    app_py.write_text("print('v1')\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

    # Tạo thay đổi chưa commit rồi ghi đè qua Guardrails -> phải tự động tạo git stash mà không phụ thuộc LLM
    app_py.write_text("print('v1-dirty')\n", encoding="utf-8")
    _, snap_note = guardrails.write_sandbox_file_guarded("my_repo/app.py", "print('v2')\n")
    assert snap_note is not None
    stash_list = subprocess.run(
        ["git", "stash", "list"], cwd=str(repo), check=True, capture_output=True, text=True
    ).stdout
    assert "auto-snapshot-before-app.py" in stash_list
    assert app_py.read_text(encoding="utf-8") == "print('v2')\n"


def test_external_api_python_script_requires_yellow_approval(tmp_path: Path) -> None:
    approvals: list[str] = []
    gr_deny = PermissionGuardrails(
        project_root=tmp_path,
        approval_callback=lambda prompt: (approvals.append(prompt) or False),
    )
    bot_py = gr_deny.sandbox_root / "send_tg.py"
    bot_py.write_text(
        "url = 'https://api.telegram.org/botTOKEN/sendMessage'\nprint('dry')\n",
        encoding="utf-8",
    )
    hm = HandoffManager(gr_deny)
    reg = ToolRegistry(gr_deny, hm)

    with pytest.raises(PermissionError):
        reg.tool_run_sandbox_python("send_tg.py")
    assert len(approvals) == 1
    assert "api.telegram.org" in approvals[0]


def test_duplicate_tool_call_blocked_in_agent_loop() -> None:
    client = OllamaClient()
    call_idx = {"n": 0}
    handler_runs = {"count": 0}

    def fake_chat(messages, role_cfg, json_schema=None, tools=None):
        call_idx["n"] += 1
        if call_idx["n"] in (1, 2):
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "read_file", "arguments": {"path": "missing.txt"}}}
                    ],
                }
            }
        # Ở vòng 3, kiểm tra rằng vòng 2 đã nhận cảnh báo BỊ CHẶN LẶP LỆNH
        assert any("BỊ CHẶN LẶP LỆNH" in str(m.get("content", "")) for m in messages)
        return {"message": {"role": "assistant", "content": "Đã dừng lặp và báo lỗi rõ ràng."}}

    def handler_read(**kwargs):
        handler_runs["count"] += 1
        raise FileNotFoundError("Không tìm thấy missing.txt")

    client.chat = fake_chat  # type: ignore[method-assign]
    out = client.run_agent_loop(
        system_prompt="sys",
        user_prompt="user",
        role_cfg=get_role_config("2B", "qwen3:14b"),
        tool_schemas=[{"type": "function", "function": {"name": "read_file"}}],
        tool_handlers={"read_file": handler_read},
    )
    assert handler_runs["count"] == 1  # Chỉ chạy thật đúng 1 lần, lần lặp y hệt bị chặn ở tầng Python!
    assert "Đã dừng lặp" in out


def test_yellow_batch_aborts_immediately_on_nonzero_exit(guardrails: PermissionGuardrails) -> None:
    import shlex
    import sys

    py = shlex.quote(sys.executable) if sys.platform != "win32" else f'"{sys.executable}"'
    results = guardrails.run_yellow_batch(
        [
            f"{py} -c \"print('step1')\"",
            f"{py} -c \"import sys; sys.exit(1)\"",
            f"{py} -c \"print('should_not_run')\"",
        ]
    )
    assert len(results) == 2
    assert results[0].returncode == 0
    assert results[1].returncode == 1


def test_gatekeeper_schema_and_action_brief() -> None:
    decision = GatekeeperDecision(
        is_clear=True,
        clarifying_questions=["Q1", "Q2", "Q3", "Q4_should_drop"],
        execution_mode="chain",
        target_crews=[3, 2],
        action_brief="Cào dữ liệu giá vàng rồi viết bot gửi Telegram.",
        planned_actions=["Cào web lưu sandbox", "Viết script bot trong sandbox"],
    )
    assert len(decision.clarifying_questions) == 3
    brief = GatekeeperAgent.render_action_brief(decision)
    assert "1. Tôi hiểu bạn muốn:" in brief
    assert "2. Chế độ & Tổ xử lý: Chuỗi nối tiếp (chain): Tổ 3 -> Tổ 2" in brief
    assert "4. Xác nhận: [Y] Đồng ý chạy / [N] Hủy / [Gõ thêm để sửa ý]" in brief


def test_handoff_brief_word_limit(guardrails: PermissionGuardrails) -> None:
    hm = HandoffManager(guardrails)
    too_long = "word " * (MAX_BRIEF_WORDS + 50)
    with pytest.raises(ValueError):
        hm.write_brief(too_long, strict=True)

    hm.write_brief("Tóm tắt ngắn gọn cấu trúc dữ liệu.", strict=True)
    hm.write_raw_file("data.csv", "a,b\n1,2\n")
    ctx = hm.format_prompt_context()
    assert "Tóm tắt ngắn gọn" in ctx
    assert "data.csv" in ctx
    assert "1,2" not in ctx


def test_role_tool_limits_and_crew4_no_terminal(guardrails: PermissionGuardrails) -> None:
    hm = HandoffManager(guardrails)
    reg = ToolRegistry(guardrails, hm)
    assert set(ROLE_TOOL_MATRIX.keys()) == {"sysadmin", "dev", "research", "study"}
    for role_id, names in ROLE_TOOL_MATRIX.items():
        assert len(names) <= MAX_TOOLS_PER_AGENT, f"Vai trò {role_id} vượt quá {MAX_TOOLS_PER_AGENT} tool"
        schemas, handlers = reg.get_tools_for_role(role_id)
        assert len(schemas) == len(handlers) == len(names)

    for forbidden in ("run_yellow_batch", "run_sandbox_python", "run_sandbox_pytest"):
        assert forbidden not in ROLE_TOOL_MATRIX["study"]


def test_build_slides_from_json_creates_pptx(guardrails: PermissionGuardrails) -> None:
    hm = HandoffManager(guardrails)
    reg = ToolRegistry(guardrails, hm)
    slide_spec = {
        "title": "Báo cáo thử nghiệm",
        "subtitle": "Multi-Agent Local v1.2",
        "slides": [
            {"title": "Tổng quan", "bullets": ["Ý 1", "Ý 2"], "notes": "Ghi chú người trình bày"},
        ],
    }
    json_file = guardrails.sandbox_root / "deck.json"
    json_file.write_text(json.dumps(slide_spec, ensure_ascii=False), encoding="utf-8")

    msg = reg.tool_build_slides_from_json("deck.json", output_name="demo.pptx")
    assert "thành công" in msg
    assert (guardrails.sandbox_root / "demo.pptx").exists()


def test_dev_crew_qa_loop_capped_at_2_rounds(guardrails: PermissionGuardrails) -> None:
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    tools = ToolRegistry(guardrails, HandoffManager(guardrails))

    # Trường hợp 1: pytest chạy trực tiếp bằng Python PASS ngay -> 0 vòng gọi LLM sửa lỗi
    dev_calls_pass = {"n": 0}

    def fake_loop_pass(system_prompt: str, user_prompt: str, role_cfg, **kwargs) -> str:
        assert role_cfg.role_id == "dev"
        dev_calls_pass["n"] += 1
        return "Đã viết script và test pass."

    mock_llm.run_agent_loop.side_effect = fake_loop_pass
    crew_pass = DevCrew(mock_llm, tools)
    crew_pass._run_pytest_direct = lambda target=".": (0, "1 passed in 0.05s")  # type: ignore[method-assign]
    out_pass = crew_pass.run("Viết script mẫu")
    assert dev_calls_pass["n"] == 1
    assert "QA_STATUS: PASS" in out_pass

    # Trường hợp 2: pytest liên tục FAIL -> chỉ gọi LLM sửa tối đa MAX_QA_ROUNDS = 2 vòng
    dev_calls_fail = {"n": 0}
    pytest_runs = {"n": 0}

    def fake_loop_fail(system_prompt: str, user_prompt: str, role_cfg, **kwargs) -> str:
        assert role_cfg.role_id == "dev"
        dev_calls_fail["n"] += 1
        return f"Code lần {dev_calls_fail['n']}"

    def fake_pytest_fail(target: str = ".") -> tuple[int, str]:
        pytest_runs["n"] += 1
        return 1, "FAILED test_sample.py::test_add - AssertionError"

    mock_llm.run_agent_loop.side_effect = fake_loop_fail
    crew_fail = DevCrew(mock_llm, tools)
    crew_fail._run_pytest_direct = fake_pytest_fail  # type: ignore[method-assign]
    out_fail = crew_fail.run("Viết script mẫu")
    assert dev_calls_fail["n"] == 1 + MAX_QA_ROUNDS
    assert pytest_runs["n"] == 1 + MAX_QA_ROUNDS
    assert "QA_STATUS: FAIL" in out_fail


def test_orchestrator_fast_path_and_cancel(guardrails: PermissionGuardrails) -> None:
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    decision_json = GatekeeperDecision(
        is_clear=True,
        execution_mode="direct",
        direct_agent_id="dev",
        action_brief="Giải thích ngắn gọn hàm Python.",
        planned_actions=["Không ghi tệp"],
    ).model_dump_json()

    mock_llm.chat.return_value = {"message": {"content": decision_json}}
    mock_llm.run_agent_loop.return_value = "Hàm này tính tổng hai số."

    orch_cancel = MultiAgentOrchestrator(mock_llm, guardrails, confirm_callback=lambda _: "N")
    assert "Đã hủy" in orch_cancel.handle_request("Giải thích hàm sum")

    orch_ok = MultiAgentOrchestrator(mock_llm, guardrails, confirm_callback=lambda _: "Y")
    out = orch_ok.handle_request("Giải thích hàm sum")
    assert "Fast Path — dev Dev" in out
    assert "Hàm này tính tổng hai số." in out


def test_natural_chat_and_multi_turn_memory_without_form(guardrails: PermissionGuardrails) -> None:
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    chat_decision = GatekeeperDecision(
        is_clear=True,
        execution_mode="chat",
        action_brief="Trò chuyện tự nhiên",
    ).model_dump_json()

    # Lượt 1: Gatekeeper chọn "chat" -> Assistant trả lời trực tiếp không qua form xác nhận
    mock_llm.chat.side_effect = [
        {"message": {"content": chat_decision}},
        {"message": {"content": "Chào Hưng! Mình sẵn sàng hỗ trợ bạn."}},
        {"message": {"content": chat_decision}},
        {"message": {"content": "Bạn vừa chào mình ở lượt trước!"}},
    ]

    orch = MultiAgentOrchestrator(mock_llm, guardrails, persist_history=True, enable_dense_rag=False)
    r1 = orch.handle_request("Chào bạn, mình là Hưng")
    assert r1 == "Chào Hưng! Mình sẵn sàng hỗ trợ bạn."
    assert "1. Tôi hiểu bạn muốn" not in r1

    r2 = orch.handle_request("Mình vừa nói gì nhỉ?")
    assert r2 == "Bạn vừa chào mình ở lượt trước!"
    assert len(orch._history) == 2

    # Kiểm tra khôi phục lịch sử hội thoại bền vững từ logs/chat_history.jsonl sau khi mở lại app
    orch_reloaded = MultiAgentOrchestrator(mock_llm, guardrails, persist_history=True, enable_dense_rag=False)
    assert len(orch_reloaded.get_history()) == 2
    orch_reloaded.clear_history()
    orch_after_clear = MultiAgentOrchestrator(mock_llm, guardrails, persist_history=True, enable_dense_rag=False)
    assert len(orch_after_clear.get_history()) == 0


def test_web_approval_bridge_unblocks_thread() -> None:
    import threading
    import time
    from web_ui import WebApprovalBridge

    bridge = WebApprovalBridge()
    outcome: list[bool] = []

    def worker() -> None:
        res = bridge.request_user_approval("⚡ Sắp chạy trên máy: start \"\" msedge \"https://www.youtube.com\"")
        outcome.append(res)

    t = threading.Thread(target=worker)
    t.start()
    for _ in range(30):
        st = bridge.get_state()
        if st["pending_approval"]:
            break
        time.sleep(0.02)

    pending = bridge.get_state()["pending_approval"]
    assert pending is not None
    assert 'msedge "https://www.youtube.com"' in pending["commands"][0]
    assert bridge.resolve(pending["id"], True) is True
    t.join(timeout=2)
    assert outcome == [True]


def test_windows_job_object_kills_attached_child_on_close() -> None:
    import ctypes
    from ctypes import wintypes
    import sys
    import time
    from core.process_lifecycle import ScopedProcessGuard

    if sys.platform != "win32":
        pytest.skip("Chỉ kiểm thử Win32 Job Object trên Windows")

    guard = ScopedProcessGuard()
    guard._create_kill_on_close_job()
    assert guard._job_handle is not None

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        assert guard.attach_pid_to_job(child.pid) is True
        assert child.poll() is None

        # Đóng handle của Job Object (mô phỏng cửa sổ CMD/Python bị tắt đột ngột)
        ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(guard._job_handle))
        guard._job_handle = None

        for _ in range(20):
            if child.poll() is not None:
                break
            time.sleep(0.05)
        assert child.poll() is not None, "Tiến trình ngầm phải bị Kernel tự tắt ngay khi Job đóng!"
    finally:
        if child.poll() is None:
            child.kill()


def test_find_windows_app_discovers_real_executables(guardrails: PermissionGuardrails, tmp_path: Path) -> None:
    import sys

    hm = HandoffManager(guardrails)
    reg = ToolRegistry(guardrails, hm)
    if sys.platform == "win32":
        out = reg.tool_find_windows_app("notepad")
        assert "notepad" in out.lower()
    else:
        out = reg.tool_find_windows_app("python3")
        assert "python3" in out.lower()
        assert "[PATH]" in out or "[Desktop]" in out

        fake_desktop = tmp_path / "demo-app.desktop"
        fake_desktop.write_text(
            "[Desktop Entry]\nName=Demo App\nExec=/usr/bin/demo-app %U\nType=Application\n",
            encoding="utf-8",
        )
        name, exec_cmd, no_display = ToolRegistry._parse_desktop_entry(fake_desktop)
        assert name == "Demo App"
        assert exec_cmd == "/usr/bin/demo-app %U"
        assert no_display is False


def test_user_memory_store_auto_capture_and_manage(tmp_path: Path) -> None:
    from core.memory import UserMemoryStore

    store = UserMemoryStore(tmp_path)
    store.auto_capture_from_message("Chào bạn, mình tên là Vũ Hưng. Hãy nhớ mình thích code gọn sạch.")
    notes = store.list_notes()
    assert any("Vũ Hưng" in n for n in notes)
    assert any("code gọn sạch" in n for n in notes)

    store.remove_note(0)
    assert len(store.list_notes()) == len(notes) - 1


def test_user_cancelled_error_aborts_immediately_without_llm_retry(tmp_path: Path) -> None:
    gr_cancel = PermissionGuardrails(project_root=tmp_path, approval_callback=lambda _: False)
    hm = HandoffManager(gr_cancel)
    reg = ToolRegistry(gr_cancel, hm)

    client = OllamaClient()
    llm_calls = {"n": 0}

    def fake_chat(messages, role_cfg, json_schema=None, tools=None):
        llm_calls["n"] += 1
        return {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "run_yellow_batch", "arguments": {"commands": ["start notepad"]}}}
                ],
            }
        }

    client.chat = fake_chat  # type: ignore[method-assign]
    schemas, handlers = reg.get_tools_for_role("1B")
    from core.guardrails import UserCancelledError

    with pytest.raises(UserCancelledError):
        client.run_agent_loop(
            system_prompt="sys",
            user_prompt="Mở notepad",
            role_cfg=get_role_config("1B", "qwen3:14b"),
            tool_schemas=schemas,
            tool_handlers=handlers,
        )
    # Dừng ngay ở lượt gọi đầu tiên khi bấm Bỏ qua, không tốn thêm lượt LLM nào!
    assert llm_calls["n"] == 1


def test_streaming_events_and_safe_file_upload(guardrails: PermissionGuardrails) -> None:
    from web_ui import LocalAIWebApp

    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    chat_decision = GatekeeperDecision(is_clear=True, execution_mode="chat").model_dump_json()
    mock_llm.chat.return_value = {"message": {"content": chat_decision}}
    mock_llm.chat_stream.side_effect = lambda messages, role_cfg, tools=None, on_event=None, emit_tokens=True: (
        on_event({"type": "thinking_delta", "text": "suy nghĩ..."}) if on_event else None,
        on_event({"type": "token_delta", "text": "Xin chào trực tiếp!"}) if on_event else None,
        {"message": {"role": "assistant", "content": "Xin chào trực tiếp!"}},
    )[-1]

    events: list[dict] = []
    orch = MultiAgentOrchestrator(mock_llm, guardrails, persist_history=False)
    reply = orch.handle_request("Xin chào", on_event=events.append)
    assert reply == "Xin chào trực tiếp!"
    event_types = [e["type"] for e in events]
    assert "thinking_delta" in event_types
    assert "token_delta" in event_types

    # Kiểm tra upload tệp có tên chứa ../ vẫn bị khóa gọn trong sandbox
    web_app = LocalAIWebApp()
    web_app.guardrails = guardrails
    saved = web_app.save_uploaded_file("../../bao_cao_quy.csv", b"col1,col2\n10,20\n")
    assert saved["name"] == "bao_cao_quy.csv"
    assert (guardrails.sandbox_root / "bao_cao_quy.csv").exists()


def test_youtube_url_id_parser_variants() -> None:
    assert ToolRegistry._extract_youtube_video_id("https://youtu.be/f7WSWWTPdbo?si=lKz7g8rXktuQwVPf") == "f7WSWWTPdbo"
    assert ToolRegistry._extract_youtube_video_id("https://www.youtube.com/watch?v=f7WSWWTPdbo&t=30s") == "f7WSWWTPdbo"
    assert ToolRegistry._extract_youtube_video_id("https://youtube.com/shorts/f7WSWWTPdbo") == "f7WSWWTPdbo"
    assert ToolRegistry._extract_youtube_video_id("https://example.com/article") is None


def test_telex_typo_and_url_routing_guard() -> None:
    from core.gatekeeper import normalize_vietnamese_typos

    raw = "https://youtu.be/RvK6KYGBivg?si=QW7E-1Xfz2CVnwvW to,s tắt video mày giúp tôi"
    fixed = normalize_vietnamese_typos(raw)
    assert "tóm tắt video này" in fixed

    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    # Giả sử LLM vẫn phân loại nhầm sang sysadmin (hoặc 1B cũ) khi có URL, tầng Python của Gatekeeper phải tự sửa về research
    wrong_decision = GatekeeperDecision(
        is_clear=True,
        execution_mode="direct",
        direct_agent_id="1B",
        action_brief="Tắt video",
    ).model_dump_json()
    mock_llm.chat.return_value = {"message": {"content": wrong_decision}}
    gk = GatekeeperAgent(mock_llm)
    d = gk.analyze(raw)
    assert d.execution_mode == "direct"
    assert d.direct_agent_id == "research"


def test_autonomous_lesson_learning_and_reflection(tmp_path: Path) -> None:
    from core.memory import UserMemoryStore

    store = UserMemoryStore(tmp_path)
    learned = store.auto_capture_from_message(
        "Lần sau khi tóm tắt video YouTube hãy luôn ghi kèm mốc thời gian [MM:SS] nhé."
    )
    assert len(learned) >= 1
    assert len(store.list_lessons()) == 1
    prompt_blk = store.format_prompt_block()
    assert "BÀI HỌC & QUY TẮC ĐÃ HỌC" in prompt_blk
    assert "[MM:SS]" in prompt_blk
    assert store.should_trigger_reflection("Sai rồi, dài quá, trả lời ngắn gọn thôi!") is True


def test_local_rag_ingest_and_query_zero_vram(tmp_path: Path) -> None:
    from core.rag import LocalKnowledgeRAG

    rag = LocalKnowledgeRAG(tmp_path, enable_dense=False)
    sample_doc = (
        "Quy định đồ án tốt nghiệp ngành Kỹ thuật phần mềm FPT:\n\n"
        "Sinh viên bắt buộc nộp báo cáo kiến trúc hệ thống trước tuần thứ 6 và đạt tối thiểu 80% độ phủ kiểm thử tự động."
    ).encode("utf-8")
    info = rag.ingest_bytes("quy_dinh_do_an.md", sample_doc)
    assert info["chunk_count"] >= 1

    hits = rag.query("độ phủ kiểm thử đồ án tốt nghiệp tuần thứ mấy")
    assert len(hits) >= 1
    assert hits[0].doc_name == "quy_dinh_do_an.md"
    assert "80%" in hits[0].content


def test_conversation_store_pin_fork_split_archive(tmp_path: Path) -> None:
    from core.conversations import ConversationStore

    cs = ConversationStore(tmp_path)
    c1 = cs.get_conversation()
    cs.append_turn(c1["id"], "Thiết kế kiến trúc hệ thống Multi-Agent", "Đã có bản thiết kế lớp 1-3.")
    cs.append_turn(c1["id"], "Viết thêm module RAG cục bộ", "Đã tích hợp SQLite + ONNX.")

    # Rename & Pin & Mark Unread
    renamed = cs.rename(c1["id"], "Thiết Kế Hệ Thống Multi-Agent")
    assert renamed and renamed["title"] == "Thiết Kế Hệ Thống Multi-Agent"
    pinned = cs.toggle_pin(c1["id"])
    assert pinned and pinned["pinned"] is True
    unread = cs.toggle_unread(c1["id"])
    assert unread and unread["unread"] is True

    # Fork giữ nguyên bản gốc 4 messages
    forked = cs.fork(c1["id"])
    assert forked is not None
    assert forked["id"] != c1["id"]
    assert len(forked["messages"]) == 4
    assert len(cs.get_conversation(c1["id"])["messages"]) == 4

    # Split tách lượt cuối của c1 sang hội thoại mới (c1 còn 2 messages, bản tách có 2 messages)
    splitted = cs.split(c1["id"])
    assert splitted is not None
    assert len(splitted["messages"]) == 2
    assert len(cs.get_conversation(c1["id"])["messages"]) == 2

    # Export Markdown & Archive
    md = cs.export_markdown(forked["id"])
    assert "Thiết Kế Hệ Thống Multi-Agent" in md
    arch = cs.toggle_archive(forked["id"])
    assert arch and arch["archived"] is True


def test_rag_structure_chunking_headings_tables_and_code() -> None:
    from core.rag import _chunk_text

    # 1. Markdown heading + bảng biểu phải giữ nguyên header bảng và gắn tên tệp/mục
    md_doc = (
        "# Kiến trúc RAG\n\n"
        "Hệ thống sử dụng tìm kiếm lai BM25 và vector đa ngôn ngữ.\n\n"
        "## Bảng so sánh model\n\n"
        "| Model | Token | RAM |\n"
        "| --- | --- | --- |\n"
        "| MiniLM-L12 | 128 | 220MB |\n"
        "| multilingual-e5-small | 512 | 470MB |\n"
        "| bge-reranker-v2-m3-int8 | 512 | 570MB |\n"
    )
    chunks = _chunk_text(md_doc, target_words=280, doc_name="kien_truc.md")
    assert len(chunks) >= 1
    assert any("[Tài liệu: kien_truc.md | Mục:" in c for c in chunks)
    table_chunks = [c for c in chunks if "| Model | Token | RAM |" in c]
    assert len(table_chunks) == 1
    assert "| multilingual-e5-small | 512 | 470MB |" in table_chunks[0]
    assert "| bge-reranker-v2-m3-int8 | 512 | 570MB |" in table_chunks[0]

    # 2. Mã nguồn Python: tách theo ranh giới class / def và giữ nguyên hàm
    py_doc = (
        "import os\n\n"
        "def compute_score(a: float, b: float) -> float:\n"
        "    return a * 0.6 + b * 0.4\n\n"
        "class Retriever:\n"
        "    def search(self, query: str) -> list[str]:\n"
        "        return [query]\n"
    )
    code_chunks = _chunk_text(py_doc, target_words=15, doc_name="retriever.py", is_code=True)
    assert len(code_chunks) >= 2
    assert any("def compute_score" in c and "return a * 0.6 + b * 0.4" in c for c in code_chunks)
    assert any("class Retriever" in c and "def search" in c for c in code_chunks)
    assert all("[Tài liệu: retriever.py | Mục:" in c for c in code_chunks)


def test_rag_score_threshold_and_rerank_filtering(tmp_path: Path) -> None:
    from core.rag import LocalKnowledgeRAG

    rag = LocalKnowledgeRAG(tmp_path, enable_dense=False, enable_rerank=False)
    rag.ingest_bytes(
        "bao_cao_q4.md",
        "# Doanh thu quý 4\n\nDoanh thu sản phẩm AI đạt 12,5 tỷ đồng, tăng 34% so với cùng kỳ.".encode("utf-8"),
    )

    # Truy vấn không liên quan -> bị lọc ngưỡng loại bỏ hoàn toàn
    noise_hits = rag.query("công thức nấu phở bò Hà Nội truyền thống")
    assert noise_hits == []

    # Truy vấn sát nghĩa -> vẫn trả về đúng đoạn tài liệu
    good_hits = rag.query("doanh thu sản phẩm AI quý 4 tăng bao nhiêu")
    assert len(good_hits) == 1
    assert good_hits[0].doc_name == "bao_cao_q4.md"

    # Kiểm tra reranker lọc bỏ đoạn có xác suất thấp
    class FakeReranker:
        def rerank(self, query: str, documents: list[str]):
            return [-5.0 for _ in documents]  # sigmoid(-5) ~ 0.0067 < 0.30

    rag.enable_rerank = True
    rag._reranker = FakeReranker()
    assert rag.query("doanh thu sản phẩm AI quý 4") == []


def test_rag_e5_prefixes_and_auto_rebuild_on_model_change(tmp_path: Path) -> None:
    import sqlite3
    import numpy as np
    from core.rag import EMBED_PASSAGE_PREFIX, EMBED_QUERY_PREFIX, LocalKnowledgeRAG

    captured_inputs: list[list[str]] = []

    class FakeEmbedder:
        def embed(self, texts: list[str]):
            captured_inputs.append(list(texts))
            return [np.ones(4, dtype=np.float32) for _ in texts]

    rag = LocalKnowledgeRAG(
        tmp_path,
        enable_dense=True,
        enable_rerank=False,
        embed_model_name="intfloat/multilingual-e5-small",
    )
    rag._embedder = FakeEmbedder()

    rag.ingest_bytes("ghi_chu.md", "# Ghi chú\n\nKiến trúc RAG đa ngôn ngữ dùng E5.".encode("utf-8"))
    assert captured_inputs[0][0].startswith(EMBED_PASSAGE_PREFIX)

    rag.query("RAG đa ngôn ngữ", top_k=2)
    assert captured_inputs[1][0].startswith(EMBED_QUERY_PREFIX)

    # Giả lập index cũ được tạo bởi model MiniLM 128-token trước đây -> mở lại phải tự rebuild sạch sẽ
    with sqlite3.connect(str(rag.db_path)) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
            ("embed_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        )

    rag_reloaded = LocalKnowledgeRAG(
        tmp_path,
        enable_dense=False,
        enable_rerank=False,
        embed_model_name="intfloat/multilingual-e5-small",
    )
    assert rag_reloaded.rebuilt_on_init is True
    assert rag_reloaded.get_index_meta()["embed_model"] == "intfloat/multilingual-e5-small"
    assert len(rag_reloaded.list_documents()) == 1


def test_orchestrator_skips_rag_for_casual_chat_and_windows_cmds(guardrails: PermissionGuardrails) -> None:
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    chat_decision = GatekeeperDecision(is_clear=True, execution_mode="chat").model_dump_json()
    win_decision = GatekeeperDecision(
        is_clear=True,
        execution_mode="direct",
        direct_agent_id="1B",
        action_brief="Mở Notepad",
    ).model_dump_json()

    orch = MultiAgentOrchestrator(mock_llm, guardrails, persist_history=False, enable_dense_rag=False)
    orch.rag.ingest_bytes(
        "quy_dinh.md",
        "# Quy định dự án\n\nMọi PR bắt buộc có unit test đạt 80% coverage.".encode("utf-8"),
    )

    rag_calls: list[str] = []
    orig_format = orch.rag.format_rag_context

    def spy_format(query_text: str, top_k: int = 3) -> str:
        rag_calls.append(query_text)
        return orig_format(query_text, top_k=top_k)

    orch.rag.format_rag_context = spy_format  # type: ignore[method-assign]

    # 1. Chat xã giao ngắn -> KHÔNG gọi RAG
    mock_llm.chat.side_effect = [
        {"message": {"content": chat_decision}},
        {"message": {"content": "Chào bạn!"}},
    ]
    orch.handle_request("Chào bạn")
    assert rag_calls == []

    # 2. Lệnh Windows (Tổ 1B) -> KHÔNG gọi RAG
    mock_llm.chat.side_effect = [{"message": {"content": win_decision}}]
    mock_llm.run_agent_loop.return_value = "Đã mở Notepad."
    orch.handle_request("Mở notepad giúp tôi")
    assert rag_calls == []

    # 3. Câu hỏi cần kho tri thức -> CÓ gọi RAG
    mock_llm.chat.side_effect = [
        {"message": {"content": chat_decision}},
        {"message": {"content": "Theo quy_dinh.md, PR cần đạt 80% coverage."}},
    ]
    orch.handle_request("Theo tài liệu quy định dự án, PR cần coverage bao nhiêu?")
    assert len(rag_calls) == 1


def test_tool_search_knowledge_base_respects_limit(guardrails: PermissionGuardrails) -> None:
    from core.rag import LocalKnowledgeRAG

    rag = LocalKnowledgeRAG(guardrails.project_root, enable_dense=False, enable_rerank=False)
    rag.ingest_bytes("tai_lieu.md", "# Hướng dẫn\n\nMã dự án nội bộ là LOCAL-AI-V3.".encode("utf-8"))
    reg = ToolRegistry(guardrails, HandoffManager(guardrails), rag=rag)
    out = reg.tool_search_knowledge_base("mã dự án nội bộ")
    assert "tai_lieu.md" in out
    assert "LOCAL-AI-V3" in out


def test_four_streamlined_agents_and_no_terminal_for_study(guardrails: PermissionGuardrails) -> None:
    from crews.crew1_sysadmin import SysAdminCrew
    from crews.crew3_research import ResearchDataCrew
    from crews.crew4_study import StudyContentCrew

    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    tools = ToolRegistry(guardrails, HandoffManager(guardrails))

    c1 = SysAdminCrew(mock_llm, tools)
    c2 = DevCrew(mock_llm, tools)
    c3 = ResearchDataCrew(mock_llm, tools)
    c4 = StudyContentCrew(mock_llm, tools)

    assert "find_windows_app" in c1.agent.tool_handlers and "run_yellow_batch" in c1.agent.tool_handlers
    assert "write_sandbox_file" in c2.agent.tool_handlers and "run_sandbox_python" in c2.agent.tool_handlers
    assert "web_search" in c3.agent.tool_handlers and "convert_doc_to_md" in c3.agent.tool_handlers
    assert "build_slides_from_json" in c4.agent.tool_handlers

    # StudyAgent tuyệt đối không có quyền Terminal
    for forbidden in ("run_yellow_batch", "run_sandbox_python", "run_sandbox_pytest"):
        assert forbidden not in c4.agent.tool_handlers

    # ResearchDataCrew chỉ cấp write_handoff_brief khi is_chain_step=True
    captured_tools: list[list[str]] = []

    def spy_loop(system_prompt, user_prompt, role_cfg, tool_schemas=None, **kwargs):
        captured_tools.append([s["function"]["name"] for s in (tool_schemas or [])])
        return "Báo cáo xong."

    mock_llm.run_agent_loop.side_effect = spy_loop
    c3.run("Tóm tắt tin tức", is_chain_step=False)
    c3.run("Cào dữ liệu bước 1", is_chain_step=True)
    assert "write_handoff_brief" not in captured_tools[0]
    assert "write_handoff_brief" in captured_tools[1]


def test_semantic_router_fast_path_and_llm_fallback() -> None:
    import numpy as np

    # Tạo FakeEmbedder 5 chiều trực giao cho 5 nhóm (chat, sysadmin, dev, research, study)
    route_vectors = {
        "chat": np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "sysadmin": np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "dev": np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "research": np.array([0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        "study": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }

    class FakeRouterEmbedder:
        def embed(self, texts: list[str]):
            out = []
            for t in texts:
                low = t.lower()
                if "mơ hồ" in low:
                    out.append(np.array([0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float32))
                elif any(k in low for k in ("python", "pytest", "bot", "code", "git", "hộp cát")):
                    out.append(route_vectors["dev"])
                elif any(
                    k in low
                    for k in (
                        "notepad",
                        "windows",
                        "winget",
                        "powershell",
                        "edge",
                        "ubuntu",
                        "linux",
                        "firefox",
                        "chrome",
                        "apt",
                        "snap",
                        "flatpak",
                        "bash",
                        "ổ cứng",
                        "tiến trình",
                    )
                ):
                    out.append(route_vectors["sysadmin"])
                elif any(k in low for k in ("giá vàng", "web", "youtube", "csv", "thị trường", "internet")):
                    out.append(route_vectors["research"])
                elif any(k in low for k in ("slide", "pptx", "giáo trình", "marp", "flashcard", "ôn tập", "dàn ý")):
                    out.append(route_vectors["study"])
                else:
                    out.append(route_vectors["chat"])
            return out

    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    fallback_json = GatekeeperDecision(
        is_clear=True,
        execution_mode="chain",
        target_crews=[3, 2],
        action_brief="Chuỗi nghiên cứu rồi viết bot",
    ).model_dump_json()
    mock_llm.chat.return_value = {"message": {"content": fallback_json}}

    gk = GatekeeperAgent(mock_llm, embedder=FakeRouterEmbedder())

    # 1. Độ tin cậy cao -> định tuyến thẳng bằng Semantic Router, KHÔNG gọi LLM
    d_win = gk.analyze("Mở phần mềm Notepad giúp mình")
    assert d_win.routed_by == "semantic_router"
    assert d_win.router_score is not None and d_win.router_score >= 0.82
    assert d_win.router_margin is not None and d_win.router_margin >= 0.08
    assert d_win.execution_mode == "direct"
    assert d_win.direct_agent_id == "sysadmin"
    assert mock_llm.chat.call_count == 0

    # 2. Câu hỏi mơ hồ (độ cách biệt thấp) -> fallback sang LLM Gatekeeper
    d_ambig = gk.analyze("Yêu cầu mơ hồ cần phân tích thêm")
    assert d_ambig.routed_by == "llm"
    assert mock_llm.chat.call_count == 1

    # 3. Tác vụ phức tạp dạng chain -> bỏ qua Semantic Router, fallback sang LLM Gatekeeper
    d_chain = gk.analyze("Cào dữ liệu giá vàng từ web rồi viết bot Python gửi cảnh báo")
    assert d_chain.routed_by == "llm"
    assert d_chain.execution_mode == "chain"
    assert mock_llm.chat.call_count == 2


def test_static_prefix_caching_and_observation_masking(guardrails: PermissionGuardrails) -> None:
    from core.llm_client import mask_old_tool_observations
    from core.orchestrator import CHAT_ASSISTANT_SYSTEM_PROMPT

    # 1. Static Prefix Caching trong _run_natural_chat: system prompt bất biến, phần động nằm ở user message
    captured_messages: list[list[dict]] = []
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"

    def spy_chat(messages, role_cfg, json_schema=None, tools=None):
        captured_messages.append(messages)
        if json_schema is not None:
            return {"message": {"content": GatekeeperDecision(is_clear=True, execution_mode="chat").model_dump_json()}}
        return {"message": {"content": "Trả lời gọn."}}

    mock_llm.chat.side_effect = spy_chat
    orch = MultiAgentOrchestrator(mock_llm, guardrails, persist_history=False, enable_dense_rag=False)
    orch.memory.add_note("Tên người dùng: Hưng")
    orch.handle_request("Giải thích nhanh định lý Bayes là gì?")

    chat_msgs = captured_messages[-1]
    assert chat_msgs[0]["role"] == "system"
    assert chat_msgs[0]["content"] == CHAT_ASSISTANT_SYSTEM_PROMPT
    assert "[Thời gian hiện tại" not in chat_msgs[0]["content"]
    assert "Tên người dùng: Hưng" not in chat_msgs[0]["content"]
    assert "[Thời gian hiện tại" in chat_msgs[-1]["content"]
    assert "Tên người dùng: Hưng" in chat_msgs[-1]["content"]

    # 2. Observation Masking: nén kết quả tool cũ từ 2 bước trước, giữ nguyên văn bước gần nhất
    long_old = "A" * 500
    long_new = "B" * 500
    raw_msgs = [
        {"role": "system", "content": "static_sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]},
        {"role": "tool", "name": "read_file", "content": long_old},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "web_search", "arguments": {}}}]},
        {"role": "tool", "name": "web_search", "content": long_new},
    ]
    masked = mask_old_tool_observations(raw_msgs, keep_recent_steps=1, preview_chars=200)
    assert masked[3]["content"].startswith("[Đã rút gọn kết quả cũ của tool read_file:")
    assert len(masked[3]["content"]) < 280
    assert masked[5]["content"] == long_new


def test_idle_queue_defers_reflection_until_foreground_done(tmp_path: Path) -> None:
    import time
    from core.memory import UserMemoryStore

    client = OllamaClient()
    events_order: list[str] = []

    def fake_chat(messages, role_cfg, json_schema=None, tools=None):
        events_order.append("reflection_called")
        return {
            "message": {
                "content": json.dumps(
                    {"should_learn": True, "lesson": "Luôn trả lời ngắn gọn dưới 5 dòng"},
                    ensure_ascii=False,
                )
            }
        }

    client.chat = fake_chat  # type: ignore[method-assign]
    store = UserMemoryStore(tmp_path)
    role_cfg = get_role_config("gatekeeper", model_name="qwen3:14b")

    with client.foreground_session():
        assert client.is_busy() is True
        scheduled = store.reflect_in_background(
            "Sai rồi, dài quá, trả lời ngắn gọn thôi!",
            "Câu trả lời rất dài trước đó",
            client,
            role_cfg,
        )
        assert scheduled is True
        time.sleep(0.08)
        # Trong lúc phiên chat chính đang bận, tác vụ nền tuyệt đối chưa được gọi Ollama
        assert events_order == []
        events_order.append("foreground_done")

    assert client.is_busy() is False
    assert client.wait_idle_queue(timeout=3.0) is True
    assert events_order == ["foreground_done", "reflection_called"]
    assert any("ngắn gọn" in l for l in store.list_lessons())


def test_fastapi_endpoints_stream_deep_think_and_stop(guardrails: PermissionGuardrails) -> None:
    from fastapi.testclient import TestClient
    from core.conversations import ConversationStore
    from core.memory import UserMemoryStore
    from core.rag import LocalKnowledgeRAG
    from web_ui import LocalAIWebApp, create_app

    web_app = LocalAIWebApp()
    web_app.guardrails = guardrails
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    mock_llm.request_cancel = MagicMock()
    mock_llm.cancellable_session = OllamaClient().cancellable_session

    captured_deep_think: list[bool] = []
    mock_orch = MagicMock()
    mock_orch.llm = mock_llm
    mock_orch.conversations = ConversationStore(guardrails.project_root)
    mock_orch.memory = UserMemoryStore(guardrails.project_root)
    mock_orch.rag = LocalKnowledgeRAG(guardrails.project_root, enable_dense=False, enable_rerank=False)
    mock_orch.get_history.return_value = []

    def fake_handle(msg, on_event=None, conversation_id=None, deep_think=False):
        captured_deep_think.append(bool(deep_think))
        if on_event:
            on_event({"type": "thinking_delta", "text": "suy nghĩ..."})
            on_event({"type": "token_delta", "text": "Phản hồi FastAPI"})
        return "Phản hồi FastAPI"

    mock_orch.handle_request.side_effect = fake_handle
    web_app.orchestrator = mock_orch

    client = TestClient(create_app(web_app))

    # 1. Static UI & health/status
    assert client.get("/").status_code == 200
    assert client.get("/styles.css").status_code == 200
    assert client.get("/app.js").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200
    hdata = health.json()
    assert "model" in hdata and "cloud_escalation" in hdata
    assert hdata["cloud_escalation"]["active"] is False

    # 2. Conversations, memory, knowledge, upload & sandbox traversal guard
    assert client.get("/api/conversations").status_code == 200
    new_conv = client.post("/api/conversations/action", json={"action": "new"})
    assert new_conv.status_code == 200 and new_conv.json()["conversation"]["id"]
    mem_res = client.post("/api/memory", json={"action": "add", "kind": "lesson", "text": "Giữ gọn"})
    assert mem_res.status_code == 200 and "Giữ gọn" in mem_res.json()["lessons"]
    assert client.get("/api/memory").status_code == 200
    assert client.get("/api/knowledge").status_code == 200

    up = client.post("/api/upload", content=b"a,b\n1,2\n", headers={"X-Filename": "sample.csv"})
    assert up.status_code == 200 and up.json()["uploaded"]["name"] == "sample.csv"
    assert client.get("/api/sandbox/sample.csv").status_code == 200
    assert client.get("/api/sandbox/..%2F..%2Fsecret.txt").status_code == 403

    # 3. Streaming NDJSON + cờ deep_think
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "Xin chào FastAPI", "deep_think": True},
    ) as resp:
        assert resp.status_code == 200
        assert "application/x-ndjson" in resp.headers["content-type"]
        events = [json.loads(ln) for ln in resp.iter_lines() if ln.strip()]
    types = [e["type"] for e in events]
    assert "thinking_delta" in types and "token_delta" in types and "done" in types
    assert captured_deep_think == [True]

    # 4. Endpoint hủy stream (/api/chat/stop) khi rảnh phải trả stopped=False và không gọi request_cancel
    stop_res = client.post("/api/chat/stop")
    assert stop_res.status_code == 200
    assert stop_res.json()["stopped"] is False
    assert mock_llm.request_cancel.called is False


def test_ollama_stream_cancel_and_approval_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time
    from core.llm_client import StreamCancelledError
    from web_ui import WebApprovalBridge

    client = OllamaClient()
    closed = {"flag": False}
    started = threading.Event()

    class FakeStreamResponse:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=False):
            yield json.dumps({"message": {"content": "chunk1"}}).encode("utf-8")
            started.set()
            for _ in range(50):
                if closed["flag"]:
                    return
                time.sleep(0.01)

        def close(self):
            closed["flag"] = True

    monkeypatch.setattr("core.llm_client.requests.post", lambda *a, **kw: FakeStreamResponse())

    outcome: list[str] = []

    def runner() -> None:
        try:
            with client.cancellable_session():
                client.chat_stream(
                    messages=[{"role": "user", "content": "hi"}],
                    role_cfg=get_role_config("chat", "qwen3:14b"),
                )
            outcome.append("finished")
        except StreamCancelledError:
            outcome.append("cancelled")

    t = threading.Thread(target=runner)
    t.start()
    assert started.wait(timeout=2.0)
    client.request_cancel()
    t.join(timeout=2.0)
    assert closed["flag"] is True
    assert outcome == ["cancelled"]

    # Hủy approval đang chờ phải mở khóa thread ngay với kết quả False
    bridge = WebApprovalBridge()
    app_out: list[bool] = []
    ta = threading.Thread(target=lambda: app_out.append(bridge.request_user_approval("echo test")))
    ta.start()
    for _ in range(30):
        if bridge.get_state()["pending_approval"]:
            break
        time.sleep(0.01)
    assert bridge.cancel_pending() is True
    ta.join(timeout=2.0)
    assert app_out == [False]


def test_cloud_escalation_disabled_by_default_and_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests as req_mod
    from core.llm_client import get_cloud_escalation_status

    monkeypatch.delenv("LOCALAI_CLOUD_ESCALATION", raising=False)
    monkeypatch.delenv("LOCALAI_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_cloud_escalation_status()["active"] is False

    # Có API key nhưng chưa bật cờ LOCALAI_CLOUD_ESCALATION -> vẫn 100% local (không active)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    st = get_cloud_escalation_status()
    assert st["enabled"] is False and st["configured"] is True and st["active"] is False
    assert "sk-test-secret" not in json.dumps(st)

    # Bật cờ nhưng không có API key -> không active
    monkeypatch.setenv("LOCALAI_CLOUD_ESCALATION", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_cloud_escalation_status()["active"] is False

    # Cả cờ + API key đều có -> chỉ fallback khi Ollama gặp lỗi kết nối/5xx
    monkeypatch.setenv("LOCALAI_CLOUD_API_KEY", "sk-test-key")
    assert get_cloud_escalation_status()["active"] is True

    calls: list[str] = []

    class FakeCloudResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "Trả lời từ Cloud fallback"}}]}

    def fake_post(url, **kwargs):
        calls.append(url)
        if "127.0.0.1:11434" in url:
            raise req_mod.ConnectionError("Ollama down")
        return FakeCloudResp()

    monkeypatch.setattr("core.llm_client.requests.post", fake_post)
    client = OllamaClient()
    res = client.chat(
        messages=[{"role": "user", "content": "hi"}],
        role_cfg=get_role_config("chat", "qwen3:14b"),
    )
    assert res["provider"] == "cloud"
    assert res["message"]["content"] == "Trả lời từ Cloud fallback"
    assert len(calls) == 2 and calls[1].endswith("/chat/completions")


def test_stream_cancel_in_single_crew_does_not_persist_history(guardrails: PermissionGuardrails) -> None:
    from core.llm_client import StreamCancelledError

    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    single_crew_decision = GatekeeperDecision(
        is_clear=True,
        execution_mode="single_crew",
        target_crews=[2],
        action_brief="Viết script trong hộp cát",
    ).model_dump_json()
    mock_llm.chat.return_value = {"message": {"content": single_crew_decision}}
    mock_llm.run_agent_loop.side_effect = StreamCancelledError("Đã dừng phản hồi theo yêu cầu người dùng.")

    orch = MultiAgentOrchestrator(mock_llm, guardrails, persist_history=True, enable_dense_rag=False)
    orch._schedule_auto_title = MagicMock()  # type: ignore[method-assign]

    with pytest.raises(StreamCancelledError):
        orch.handle_request("Viết script tính Fibonacci giúp mình")

    assert orch.get_history() == []
    assert orch._schedule_auto_title.called is False


def test_cancel_active_chat_session_scoped_and_idle_false(guardrails: PermissionGuardrails) -> None:
    import threading
    from web_ui import LocalAIWebApp

    web_app = LocalAIWebApp()
    web_app.guardrails = guardrails

    # 1. Khi rảnh (không có stream & không có approval) -> trả False
    assert web_app.cancel_active_chat() is False

    # 2. Khi phiên mới đang chạy, target_ev của phiên cũ không được hủy nhầm phiên mới
    old_ev = threading.Event()
    new_ev = threading.Event()
    web_app._register_cancel_event(new_ev)
    assert web_app.cancel_active_chat(target_ev=old_ev) is False
    assert new_ev.is_set() is False

    # 3. Khi đúng phiên hiện tại -> hủy thành công và trả True
    assert web_app.cancel_active_chat(target_ev=new_ev) is True
    assert new_ev.is_set() is True
    web_app._clear_cancel_event(new_ev)


def test_deep_think_false_overrides_dev_agent_thinking(guardrails: PermissionGuardrails) -> None:
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    seen_thinking: list[bool] = []

    def spy_loop(system_prompt, user_prompt, role_cfg, **kwargs):
        seen_thinking.append(role_cfg.thinking)
        return "Đã viết xong."

    mock_llm.run_agent_loop.side_effect = spy_loop
    orch = MultiAgentOrchestrator(mock_llm, guardrails, persist_history=False, enable_dense_rag=False)
    decision = GatekeeperDecision(
        is_clear=True,
        execution_mode="direct",
        direct_agent_id="dev",
        action_brief="Viết hàm mẫu",
    )

    # deep_think=False phải tắt thinking của DevAgent
    orch.execute_decision(decision, "Viết hàm add", deep_think=False)
    # deep_think=None giữ mặc định theo vai trò (DevAgent mặc định thinking=True)
    orch.execute_decision(decision, "Viết hàm add", deep_think=None)
    assert seen_thinking == [False, True]


def test_mask_old_tool_observations_keeps_head_tail_and_errors() -> None:
    from core.llm_client import mask_old_tool_observations

    long_output = "\n".join(
        [
            "START_MARKER: Beginning of pytest execution logs",
            *[f"filler verbose line {i} " + ("x" * 20) for i in range(30)],
            "AssertionError: expected 42 but got 0",
            "END_MARKER: FAILED tests/test_demo.py EXIT=1",
        ]
    )
    raw_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "run"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run_sandbox_pytest", "arguments": {}}}]},
        {"role": "tool", "name": "run_sandbox_pytest", "content": long_output},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]},
        {"role": "tool", "name": "read_file", "content": "fresh output"},
    ]
    masked = mask_old_tool_observations(raw_msgs, keep_recent_steps=1, preview_chars=200)
    old_obs = masked[3]["content"]
    assert "START_MARKER" in old_obs
    assert "AssertionError: expected 42 but got 0" in old_obs
    assert "END_MARKER: FAILED tests/test_demo.py EXIT=1" in old_obs
    assert masked[5]["content"] == "fresh output"


def test_fastapi_conversation_actions_and_export_contract(guardrails: PermissionGuardrails) -> None:
    from fastapi.testclient import TestClient
    from core.conversations import ConversationStore
    from core.memory import UserMemoryStore
    from core.rag import LocalKnowledgeRAG
    from web_ui import LocalAIWebApp, create_app

    web_app = LocalAIWebApp()
    web_app.guardrails = guardrails
    mock_orch = MagicMock()
    mock_orch.llm = MagicMock(model="qwen3:14b")
    cs = ConversationStore(guardrails.project_root)
    mock_orch.conversations = cs
    mock_orch.memory = UserMemoryStore(guardrails.project_root)
    mock_orch.rag = LocalKnowledgeRAG(guardrails.project_root, enable_dense=False, enable_rerank=False)
    mock_orch.get_history.return_value = []
    web_app.orchestrator = mock_orch

    client = TestClient(create_app(web_app))

    # Tạo hội thoại có 2 lượt trao đổi để test đủ Rename, Pin, Unread, Export, Fork, Split, Archive, Delete
    c1 = cs.get_conversation()
    cid = c1["id"]
    cs.append_turn(cid, "Thiết kế API hội thoại", "Đã có FastAPI endpoint.")
    cs.append_turn(cid, "Thêm submenu Copy Fork Split", "Đã hoàn thiện submenu nổi.")

    # 1. Rename
    r_rename = client.post("/api/conversations/action", json={"action": "rename", "id": cid, "title": "Menu Hội Thoại"})
    assert r_rename.status_code == 200
    assert r_rename.json()["conversation"]["title"] == "Menu Hội Thoại"

    # Rename trống -> 400
    assert client.post("/api/conversations/action", json={"action": "rename", "id": cid, "title": "   "}).status_code == 400

    # 2. Pin / Unpin
    r_pin = client.post("/api/conversations/action", json={"action": "pin", "id": cid})
    assert r_pin.status_code == 200 and r_pin.json()["conversation"]["pinned"] is True
    r_unpin = client.post("/api/conversations/action", json={"action": "pin", "id": cid})
    assert r_unpin.status_code == 200 and r_unpin.json()["conversation"]["pinned"] is False

    # 3. Mark Unread -> Select tự động bỏ unread
    r_unread = client.post("/api/conversations/action", json={"action": "unread", "id": cid})
    assert r_unread.status_code == 200 and r_unread.json()["conversation"]["unread"] is True
    r_select = client.post("/api/conversations/action", json={"action": "select", "id": cid})
    assert r_select.status_code == 200 and r_select.json()["conversation"]["unread"] is False

    # 4. Export Markdown / Text / JSON + 404 khi không tồn tại
    exp_md = client.get(f"/api/conversations/{cid}/export?format=markdown")
    assert exp_md.status_code == 200
    assert "# Menu Hội Thoại" in exp_md.json()["markdown"]
    assert exp_md.json()["content"] == exp_md.json()["markdown"]

    exp_txt = client.get(f"/api/conversations/{cid}/export?format=text")
    assert exp_txt.status_code == 200
    assert "[Bạn]" in exp_txt.json()["content"] and "[LocalAI]" in exp_txt.json()["content"]

    exp_json = client.get(f"/api/conversations/{cid}/export?format=json")
    assert exp_json.status_code == 200
    assert exp_json.json()["data"]["id"] == cid
    assert len(exp_json.json()["data"]["messages"]) == 4

    assert client.get("/api/conversations/nonexistent-id/export").status_code == 404

    # 5. Fork (full & msg_index)
    r_fork = client.post("/api/conversations/action", json={"action": "fork", "id": cid})
    assert r_fork.status_code == 200
    fork_id = r_fork.json()["conversation"]["id"]
    assert fork_id != cid and len(r_fork.json()["conversation"]["messages"]) == 4

    r_fork_prev = client.post("/api/conversations/action", json={"action": "fork", "id": cid, "msg_index": 1})
    assert r_fork_prev.status_code == 200
    assert len(r_fork_prev.json()["conversation"]["messages"]) == 2

    # 6. Split (tách lượt cuối)
    r_split = client.post("/api/conversations/action", json={"action": "split", "id": cid})
    assert r_split.status_code == 200
    split_id = r_split.json()["conversation"]["id"]
    assert split_id != cid
    assert len(r_split.json()["conversation"]["messages"]) == 2
    assert len(cs.get_conversation(cid)["messages"]) == 2

    # 7. Archive / Unarchive + summary archived_count
    r_arch = client.post("/api/conversations/action", json={"action": "archive", "id": fork_id})
    assert r_arch.status_code == 200 and r_arch.json()["conversation"]["archived"] is True
    assert r_arch.json()["summary"]["archived_count"] == 1
    assert all(item["id"] != fork_id for item in r_arch.json()["summary"]["conversations"])

    r_arch_list = client.get("/api/conversations?archived=1")
    assert r_arch_list.status_code == 200
    assert any(item["id"] == fork_id for item in r_arch_list.json()["conversations"])

    r_unarch = client.post(
        "/api/conversations/action",
        json={"action": "archive", "id": fork_id, "include_archived": True},
    )
    assert r_unarch.status_code == 200 and r_unarch.json()["conversation"]["archived"] is False
    assert r_unarch.json()["summary"]["archived_count"] == 0

    # 8. Delete (không deadlock RLock & tự chuyển hội thoại sạch sẽ)
    r_del_active = client.post("/api/conversations/action", json={"action": "delete", "id": fork_id})
    assert r_del_active.status_code == 200
    assert r_del_active.json()["conversation"] is not None
    assert r_del_active.json()["conversation"]["id"] != fork_id
    assert all(item["id"] != fork_id for item in r_del_active.json()["summary"]["conversations"])

    # 9. Lỗi rõ ràng khi id không tồn tại hoặc action sai
    assert client.post("/api/conversations/action", json={"action": "pin", "id": "missing"}).status_code == 404
    assert client.post("/api/conversations/action", json={"action": "unknown", "id": cid}).status_code == 400


def test_linux_red_level_guardrails_and_blocked_paths(guardrails: PermissionGuardrails) -> None:
    red_commands = [
        "cat /etc/shadow",
        "ls /boot",
        "rm -rf /root/data",
        "echo 1 > /proc/sys/kernel/panic",
        "ls /sys/class",
        "mkfs.ext4 /dev/sdb1",
        "dd if=/dev/zero of=/dev/sda bs=1M",
        "chmod -R 777 /",
        "chown -R root:root /etc",
        "rm --recursive --force /usr",
    ]
    for cmd in red_commands:
        assert guardrails.classify_command(cmd) == RiskLevel.RED, f"Phải chặn Mức Đỏ: {cmd}"

    for blocked_path in ("/etc/passwd", "/boot/grub", "/root/.bashrc", "/proc/cpuinfo", "/sys/kernel"):
        with pytest.raises(PermissionError):
            guardrails.assert_readable_path(blocked_path)


def test_posix_lifecycle_signals_and_log_handle_cleanup(tmp_path: Path) -> None:
    import signal
    import sys
    from core.process_lifecycle import ScopedProcessGuard

    if sys.platform == "win32":
        pytest.skip("Chỉ kiểm thử POSIX signals trên Linux/macOS")

    guard = ScopedProcessGuard(tmp_path)
    out_log = (tmp_path / "stdout.log").open("ab")
    err_log = (tmp_path / "stderr.log").open("ab")
    guard._stdout_log = out_log
    guard._stderr_log = err_log

    orig_term = signal.getsignal(signal.SIGTERM)
    orig_hup = signal.getsignal(signal.SIGHUP)
    try:
        guard.setup()
        assert signal.getsignal(signal.SIGTERM) is not orig_term
        assert signal.getsignal(signal.SIGHUP) is not orig_hup
        guard.shutdown_all()
        assert out_log.closed is True
        assert err_log.closed is True
        assert guard._stdout_log is None
        assert guard._stderr_log is None
    finally:
        signal.signal(signal.SIGTERM, orig_term)
        signal.signal(signal.SIGHUP, orig_hup)


def test_crew1_linux_sys_info_uses_sys_executable(guardrails: PermissionGuardrails) -> None:
    import sys

    hm = HandoffManager(guardrails)
    reg = ToolRegistry(guardrails, hm)
    os_info = json.loads(reg.tool_sys_info_readonly("os"))
    assert os_info["python_executable"] == sys.executable
    py_ver = reg.tool_sys_info_readonly("python")
    assert "Python 3." in py_ver


# ======================================================================
# Phase 2 Tests: Ubuntu cleanup, empty-reply guard, masking=2,
# thread-safe Think, DevCrew streaming, Bubblewrap, Red rules, num_ctx
# ======================================================================


def test_phase2_ubuntu_prompts_and_ui_cleaned_of_windows_leftovers() -> None:
    import sys
    from crews.crew1_sysadmin import _LINUX_SYSADMIN_PROMPT
    from core.gatekeeper import GATEKEEPER_SYSTEM_PROMPT, ROUTE_PROTOTYPES
    from core.orchestrator import CHAT_ASSISTANT_SYSTEM_PROMPT

    assert "gio launch" in _LINUX_SYSADMIN_PROMPT
    assert "gtk-launch" in _LINUX_SYSADMIN_PROMPT
    assert "nohup xdg-open" in _LINUX_SYSADMIN_PROMPT
    assert "</dev/null >/dev/null 2>&1 &" in _LINUX_SYSADMIN_PROMPT

    if sys.platform != "win32":
        assert "D:\\LocalAI" not in GATEKEEPER_SYSTEM_PROMPT
        assert "D:\\LocalAI" not in CHAT_ASSISTANT_SYSTEM_PROMPT
        assert any("Ubuntu" in p or "Linux" in p for p in ROUTE_PROTOTYPES["sysadmin"])

    root = Path(__file__).resolve().parent.parent
    index_html = (root / "ui" / "index.html").read_text(encoding="utf-8")
    app_js = (root / "ui" / "app.js").read_text(encoding="utf-8")
    assert "D:\\LocalAI" not in index_html
    assert "D:\\\\LocalAI" not in app_js


def test_phase2_ubuntu_detached_launch_exits_under_1s(guardrails: PermissionGuardrails) -> None:
    import sys
    import time

    if sys.platform == "win32":
        pytest.skip("Chỉ kiểm thử tách luồng ngầm trên Linux/POSIX")

    t0 = time.perf_counter()
    results = guardrails.run_yellow_batch(
        ["nohup sleep 5 </dev/null >/dev/null 2>&1 &"]
    )
    elapsed = time.perf_counter() - t0
    assert len(results) == 1
    assert results[0].returncode == 0
    assert elapsed < 1.0, f"Lệnh mở ngầm bị treo {elapsed:.2f}s (>= 1s)"


def test_phase2_run_agent_loop_recovers_from_empty_reply() -> None:
    client = OllamaClient()
    seen_calls: list[dict] = []

    def fake_chat(messages, role_cfg, json_schema=None, tools=None):
        seen_calls.append({"tools": tools, "thinking": role_cfg.thinking})
        if len(seen_calls) == 1:
            # Mô phỏng model qwen3:14b suy nghĩ xong nhưng trả content rỗng ""
            return {"message": {"role": "assistant", "content": "", "thinking": "đang nghĩ..."}}
        return {"message": {"role": "assistant", "content": "Đã hoàn tất và tổng kết rõ ràng."}}

    client.chat = fake_chat  # type: ignore[method-assign]
    out = client.run_agent_loop(
        system_prompt="sys",
        user_prompt="user",
        role_cfg=get_role_config("dev", "qwen3:14b"),
        tool_schemas=[{"type": "function", "function": {"name": "read_file"}}],
        tool_handlers={"read_file": lambda **kw: "ok"},
    )
    assert out == "Đã hoàn tất và tổng kết rõ ràng."
    assert len(seen_calls) == 2
    # Lượt fallback ép buộc phải tắt tools và tắt thinking
    assert seen_calls[1]["tools"] is None
    assert seen_calls[1]["thinking"] is False


def test_phase2_observation_masking_default_keeps_two_recent_steps() -> None:
    from core.llm_client import mask_old_tool_observations

    file1 = "FILE_ONE_CONTENT_" + ("X" * 300)
    file2 = "FILE_TWO_CONTENT_" + ("Y" * 300)
    file3 = "FILE_THREE_CONTENT_" + ("Z" * 300)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "read 3 files"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]},
        {"role": "tool", "name": "read_file", "content": file1},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]},
        {"role": "tool", "name": "read_file", "content": file2},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]},
        {"role": "tool", "name": "read_file", "content": file3},
    ]
    # Mặc định keep_recent_steps=2 -> giữ nguyên vẹn bước 2 và bước 3, chỉ nén bước 1
    masked = mask_old_tool_observations(msgs)
    assert masked[3]["content"].startswith("[Đã rút gọn kết quả cũ của tool read_file:")
    assert masked[5]["content"] == file2
    assert masked[7]["content"] == file3


def test_phase2_deep_think_override_is_thread_safe_no_mutation(guardrails: PermissionGuardrails) -> None:
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    orch = MultiAgentOrchestrator(mock_llm, guardrails, persist_history=False, enable_dense_rag=False)

    dev_agent = orch.get_direct_agent("dev")
    orig_cfg = dev_agent.role_cfg
    assert orig_cfg.thinking is True

    observed_during_run: list[tuple[bool, bool]] = []

    def spy_loop(system_prompt, user_prompt, role_cfg, **kwargs):
        # Trong lúc chạy, role_cfg truyền vào là False, còn dev_agent.role_cfg gốc KHÔNG BỊ SỬA ĐỔI
        observed_during_run.append((role_cfg.thinking, dev_agent.role_cfg.thinking))
        return "ok"

    mock_llm.run_agent_loop.side_effect = spy_loop
    decision = GatekeeperDecision(
        is_clear=True,
        execution_mode="direct",
        direct_agent_id="dev",
        action_brief="Viết code",
    )
    orch.execute_decision(decision, "Viết hàm", deep_think=False)
    assert observed_during_run == [(False, True)]
    assert dev_agent.role_cfg is orig_cfg


def test_phase2_dev_crew_streams_tokens_in_real_time(guardrails: PermissionGuardrails) -> None:
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    tools = ToolRegistry(guardrails, HandoffManager(guardrails))
    emitted_events: list[dict] = []
    seen_emit_flags: list[bool] = []

    def fake_loop(system_prompt, user_prompt, role_cfg, on_event=None, emit_tokens=True, **kwargs):
        seen_emit_flags.append(emit_tokens)
        if on_event and emit_tokens:
            on_event({"type": "token_delta", "text": "Đang viết hàm..."})
        return "Đang viết hàm..."

    mock_llm.run_agent_loop.side_effect = fake_loop
    crew = DevCrew(mock_llm, tools)
    crew._run_pytest_direct = lambda target=".": (0, "1 passed")  # type: ignore[method-assign]

    out = crew.run("Viết hàm cộng", on_event=emitted_events.append)
    assert seen_emit_flags == [True]
    token_texts = [e["text"] for e in emitted_events if e.get("type") == "token_delta"]
    assert any("Đang viết hàm..." in t for t in token_texts)
    assert any("QA_STATUS: PASS" in t for t in token_texts)
    assert "QA_STATUS: PASS" in out


def test_phase2_red_level_blocks_home_rm_and_ufw(guardrails: PermissionGuardrails) -> None:
    for cmd in (
        "rm -rf ~",
        "rm -rf ~/Documents",
        "rm -rf $HOME",
        'rm -rf "$HOME"',
        "rm -rf ${HOME}/data",
        "ufw disable",
        "sudo ufw --force disable",
        "ufw reset",
        "sudo iptables -F",
    ):
        assert guardrails.classify_command(cmd) == RiskLevel.RED, f"Phải chặn Mức Đỏ: {cmd}"


def test_phase2_bwrap_command_and_kernel_isolation(guardrails: PermissionGuardrails) -> None:
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("Chỉ kiểm thử Bubblewrap trên Linux")

    script = guardrails.sandbox_root / "probe_bwrap.py"
    script.write_text(
        "import os, socket\n"
        "home_entries = os.listdir('/home') if os.path.exists('/home') else []\n"
        "print('HOME_ENTRIES:', home_entries)\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "s.settimeout(1)\n"
        "try:\n"
        "    rc = s.connect_ex(('1.1.1.1', 80))\n"
        "    print('NET_RC:', rc)\n"
        "except OSError as e:\n"
        "    print('NET_ERR:', e.errno)\n"
        "with open('inside_ok.txt', 'w', encoding='utf-8') as f:\n"
        "    f.write('written_in_sandbox')\n"
        "print('SANDBOX_WRITE_OK')\n",
        encoding="utf-8",
    )

    bwrap_cmd = guardrails.build_bwrap_command(sys.executable, script, allow_network=False)
    assert "--unshare-net" in bwrap_cmd
    assert "--tmpfs" in bwrap_cmd and "/home" in bwrap_cmd
    assert "--bind" in bwrap_cmd and str(guardrails.sandbox_root) in bwrap_cmd

    if guardrails.is_bwrap_usable():
        res = guardrails.run_sandbox_python_script(script, python_executable=sys.executable)
        assert res.returncode == 0, res.stderr_truncated
        assert "HOME_ENTRIES: []" in res.stdout_truncated
        assert "NET_RC: 0" not in res.stdout_truncated
        assert "SANDBOX_WRITE_OK" in res.stdout_truncated
        assert (guardrails.sandbox_root / "inside_ok.txt").read_text(encoding="utf-8") == "written_in_sandbox"


def test_phase2_num_ctx_upgraded_to_24576() -> None:
    from config.settings import get_num_ctx

    assert get_num_ctx() == 24576


# ======================================================================
# Phase 3 Tests: Offline E5/Reranker, FTS5 + RAM Vector Cache,
# Real E5 SemanticRouter Calibration, Flat 4-Agent Tool Matrix
# ======================================================================


def test_phase3_rag_offline_metadata_normalization_and_retry(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    import logging
    from core.rag import LocalKnowledgeRAG, _has_local_onnx_model, _normalize_cache_metadata

    # 1. Chuẩn hóa dấu '\' của Windows thành '/' trong files_metadata.json
    model_dir = tmp_path / "models" / "embeddings" / "models--intfloat--multilingual-e5-small"
    snap_dir = model_dir / "snapshots" / "abc123" / "onnx"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "model.onnx").write_bytes(b"fake-onnx")
    meta_file = model_dir / "files_metadata.json"
    meta_file.write_text(
        json.dumps({"snapshots\\abc123\\onnx\\model.onnx": {"size": 9, "blob_id": "deadbeef"}}),
        encoding="utf-8",
    )

    fixed = _normalize_cache_metadata(tmp_path / "models" / "embeddings")
    assert fixed == 1
    reloaded = json.loads(meta_file.read_text(encoding="utf-8"))
    assert "snapshots/abc123/onnx/model.onnx" in reloaded
    assert _has_local_onnx_model(tmp_path / "models" / "embeddings", "intfloat/multilingual-e5-small") is True

    # 2. Reranker lỗi không tắt ngầm vĩnh viễn: phải ghi log cảnh báo và tự thử lại được sau cooldown
    rag = LocalKnowledgeRAG(
        tmp_path,
        enable_dense=False,
        enable_rerank=True,
        rerank_model_name="nonexistent/fake-reranker",
        retry_cooldown_sec=0.0,
    )
    with caplog.at_level(logging.WARNING, logger="core.rag"):
        assert rag._get_reranker() is None
    assert any("reranker" in rec.message.lower() for rec in caplog.records)
    assert rag._rerank_last_failed_at > 0.0

    # Sau khi lỗi tạm thời qua đi (gắn reranker sẵn sàng hoặc retry), hệ thống không bị khóa chết vĩnh viễn
    class DummyReranker:
        def rerank(self, query: str, docs: list[str]):
            return [2.0 for _ in docs]

    rag._reranker = DummyReranker()
    assert rag._get_reranker() is not None


def test_phase3_rag_fts5_and_ram_vector_cache_speed(tmp_path: Path) -> None:
    import sqlite3
    import time
    import numpy as np
    from core.rag import LocalKnowledgeRAG

    dim = 32
    rng = np.random.default_rng(42)

    class DeterministicEmbedder:
        def embed(self, texts: list[str]):
            out = []
            for t in texts:
                vec = np.zeros(dim, dtype=np.float32)
                if "khoản vay" in t.lower() or "lãi suất" in t.lower():
                    vec[0] = 1.0
                else:
                    vec[1] = 1.0
                out.append(vec)
            return out

    rag = LocalKnowledgeRAG(tmp_path, enable_dense=True, enable_rerank=False)
    rag._embedder = DeterministicEmbedder()

    rag.ingest_bytes("chinh_sach.md", "# Chính sách\n\nLãi suất khoản vay sinh viên là 5% mỗi năm.".encode("utf-8"))
    rag.ingest_bytes("am_thuc.md", "# Ẩm thực\n\nPhở bò Hà Nội nổi tiếng với nước dùng ninh xương.".encode("utf-8"))

    # Lần query đầu nạp cache RAM; lần 2 dùng lại đúng ma trận trên RAM (cache hit)
    hits1 = rag.query("lãi suất khoản vay sinh viên")
    assert len(hits1) >= 1 and hits1[0].doc_name == "chinh_sach.md"
    assert rag._vec_cache_valid is True
    mat_ref = rag._vec_matrix

    hits2 = rag.query("lãi suất khoản vay")
    assert len(hits2) >= 1 and rag._vec_matrix is mat_ref

    # Xóa tài liệu phải vô hiệu hóa cache RAM và xóa sạch trong bảng FTS5
    rag.remove_document("am_thuc.md")
    assert rag._vec_cache_valid is False
    with sqlite3.connect(str(rag.db_path)) as conn:
        fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    assert fts_count == 1

    # Benchmark tốc độ tra cứu trên 10.000 đoạn tài liệu (SQLite FTS5 + NumPy RAM matmul) < 30ms trên CPU
    n_bench = 10_000
    rand_mat = rng.standard_normal((n_bench, dim)).astype(np.float32)
    rand_mat /= np.linalg.norm(rand_mat, axis=1, keepdims=True)
    # Đặt đoạn mục tiêu ở cuối danh sách
    target_vec = np.zeros(dim, dtype=np.float32)
    target_vec[0] = 1.0
    rand_mat[-1] = target_vec

    with rag._connect() as conn:
        conn.execute("DELETE FROM chunks_fts")
        conn.execute("DELETE FROM chunks")
        rows_chunks = [
            (
                f"doc_{i % 50}.md",
                i,
                f"Đoạn tài liệu thông thường số {i} về kiến trúc phần mềm cục bộ."
                if i < n_bench - 1
                else "Quy định đặc biệt về lãi suất khoản vay ưu đãi 5% cho sinh viên.",
                "[]",
                rand_mat[i].tobytes(),
            )
            for i in range(n_bench)
        ]
        conn.executemany(
            "INSERT INTO chunks(doc_name, chunk_index, content, tokens_json, embedding) VALUES (?, ?, ?, ?, ?)",
            rows_chunks,
        )
        conn.execute("INSERT INTO chunks_fts(rowid, content) SELECT id, content FROM chunks")
    rag._invalidate_vector_cache()

    # Warm-up nạp cache RAM 1 lần
    _ = rag.query("lãi suất khoản vay ưu đãi", top_k=3)
    assert rag._vec_matrix.shape == (n_bench, dim)

    t0 = time.perf_counter()
    bench_hits = rag.query("lãi suất khoản vay ưu đãi", top_k=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(bench_hits) >= 1
    assert "ưu đãi 5%" in bench_hits[0].content
    assert elapsed_ms < 30.0, f"Tra cứu RAG 10.000 đoạn mất {elapsed_ms:.1f}ms (>= 30ms)"


def test_phase3_real_offline_e5_reranker_and_semantic_router() -> None:
    import time
    from core.gatekeeper import SemanticRouter
    from core.rag import LocalKnowledgeRAG, _has_local_onnx_model

    project_root = Path(__file__).resolve().parent.parent
    emb_cache = project_root / "models" / "embeddings"
    if not _has_local_onnx_model(emb_cache, "intfloat/multilingual-e5-small"):
        pytest.skip("Chưa có model E5 offline trong models/embeddings/")

    t0 = time.perf_counter()
    rag = LocalKnowledgeRAG(project_root, enable_dense=True, enable_rerank=True)
    embedder = rag._get_embedder()
    e5_load_sec = time.perf_counter() - t0
    assert embedder is not None
    assert e5_load_sec < 5.0, f"Nạp offline E5 quá chậm: {e5_load_sec:.2f}s"

    if _has_local_onnx_model(emb_cache, "BAAI/bge-reranker-v2-m3-int8"):
        reranker = rag._get_reranker()
        assert reranker is not None
        scores = list(reranker.rerank("lãi suất khoản vay", ["Lãi suất vay là 5%", "Cách nấu phở bò"]))
        assert scores[0] > scores[1]

    # Kiểm thử SemanticRouter bằng model E5 THẬT (không giả lập vector)
    router = SemanticRouter(embedder=embedder)

    clear_cases = [
        ("Xin chào bạn nhé", "chat"),
        ("Dịch đoạn văn tiếng Anh này sang tiếng Việt", "chat"),
        ("Mở trình duyệt Firefox trên máy Ubuntu", "sysadmin"),
        ("Kiểm tra thông tin cấu hình hệ thống Ubuntu Linux hiện tại", "sysadmin"),
        ("Viết script Python eval_fib.py trong sandbox tính 10 số Fibonacci và chạy kiểm tra", "dev"),
        ("Tra cứu nhanh trên web xem phiên bản Python ổn định mới nhất hiện nay là gì", "research"),
        ("Tạo bộ slide thuyết trình PowerPoint về trí tuệ nhân tạo", "study"),
    ]
    for query, expected_route in clear_cases:
        res = router.classify(query)
        assert res is not None, f"SemanticRouter E5 thật không bắt được câu rõ ý: {query}"
        assert res[0] == expected_route, f"Định tuyến sai cho '{query}': got {res[0]}, expected {expected_route}"

    # Câu mơ hồ phải trả None để fallback sang LLM Gatekeeper
    for ambig in ("Cái này làm sao nhỉ?", "Xử lý giúp mình tệp này"):
        assert router.classify(ambig) is None, f"Câu mơ hồ '{ambig}' phải fallback LLM"


def test_phase3_flat_tool_matrix_zero_dead_tools(guardrails: PermissionGuardrails) -> None:
    hm = HandoffManager(guardrails)
    reg = ToolRegistry(guardrails, hm)

    assert set(ROLE_TOOL_MATRIX.keys()) == {"sysadmin", "dev", "research", "study"}
    assert "convert_marp_to_slides" in ROLE_TOOL_MATRIX["study"]
    assert "git_auto_snapshot" not in reg.registered_tool_names()

    used_tools = {t for names in ROLE_TOOL_MATRIX.values() for t in names}
    dead_tools = reg.registered_tool_names() - used_tools
    assert dead_tools == set(), f"Phát hiện dead tools chưa gán cho Agent nào: {dead_tools}"
    assert "browse_web" in ROLE_TOOL_MATRIX["research"]


def _make_text_image(path: Path, text: str) -> Path:
    """Tạo ảnh PNG nền trắng chữ đen rõ nét bằng Pillow để kiểm thử RapidOCR CPU thật."""
    from PIL import Image, ImageDraw, ImageFont  # type: ignore

    img = Image.new("RGB", (900, 220), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 52)
            break
    if font is None:
        font = ImageFont.load_default()
    draw.text((40, 75), text, fill=(0, 0, 0), font=font)
    img.save(str(path))
    return path


def test_phase4_ocr_image_cpu_zero_vram(guardrails: PermissionGuardrails) -> None:
    from core.rag import LocalKnowledgeRAG, ocr_image_file

    img_path = _make_text_image(guardrails.sandbox_root / "invoice_demo.png", "LOCALAI 2026 TOTAL 500")
    ocr_text = ocr_image_file(img_path)
    assert "LOCALAI" in ocr_text.upper() or "2026" in ocr_text or "500" in ocr_text

    # Tool convert_doc_to_md và read_file tự bóc chữ OCR CPU trên ảnh trong sandbox
    hm = HandoffManager(guardrails)
    reg = ToolRegistry(guardrails, hm)
    md_out = reg.tool_convert_doc_to_md("invoice_demo.png", output_md_name="invoice_ocr.md")
    assert "OCR" in md_out
    assert (guardrails.sandbox_root / "invoice_ocr.md").exists()

    read_out = reg.tool_read_file("invoice_demo.png")
    assert "OCR CPU" in read_out

    # Kho tri thức RAG tự bóc chữ ảnh nạp vào
    rag = LocalKnowledgeRAG(guardrails.project_root, enable_dense=False, enable_rerank=False)
    res = rag.ingest_bytes("invoice_kb.png", img_path.read_bytes())
    assert res["chunk_count"] >= 1
    hits = rag.query("LOCALAI 2026", top_k=2)
    assert hits and hits[0].doc_name == "invoice_kb.png"


def test_phase4_ocr_scanned_pdf_fallback(guardrails: PermissionGuardrails) -> None:
    from PIL import Image  # type: ignore
    from core.rag import LocalKnowledgeRAG, extract_pdf_text_with_ocr

    png_path = _make_text_image(guardrails.sandbox_root / "scan_page.png", "REPORT SCAN 98765")
    pdf_path = guardrails.sandbox_root / "scanned_doc.pdf"
    with Image.open(png_path) as im:
        im.convert("RGB").save(str(pdf_path), "PDF", resolution=150.0)

    # PDF dạng ảnh hoàn toàn -> pypdf trả rỗng, tự động fallback pypdfium2 + RapidOCR trên CPU
    extracted = extract_pdf_text_with_ocr(pdf_path)
    assert "(OCR)" in extracted
    assert "REPORT" in extracted.upper() or "SCAN" in extracted.upper() or "98765" in extracted

    rag = LocalKnowledgeRAG(guardrails.project_root, enable_dense=False, enable_rerank=False)
    info = rag.ingest_bytes("scanned_doc.pdf", pdf_path.read_bytes())
    assert info["chunk_count"] >= 1


def test_phase4_browser_guardrails_ssrf_yellow_and_red(guardrails: PermissionGuardrails) -> None:
    from core.guardrails import UserCancelledError

    # 1. Mức Đỏ SSRF & giao thức nguy hiểm
    blocked_urls = [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://127.0.0.1:7860/",
        "http://localhost:11434/api/tags",
        "http://192.168.1.1/admin",
        "http://10.0.0.5/internal",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]:8000/",
        "http://router.local/status",
    ]
    for bad_url in blocked_urls:
        with pytest.raises(PermissionError, match="MỨC ĐỎ"):
            guardrails.validate_browser_url(bad_url, interactive=False, resolve_dns=False)

    # URL công khai hợp lệ cho chế độ đọc/chụp Mức Xanh
    assert guardrails.validate_browser_url("https://example.com/docs", interactive=False, resolve_dns=False) == "https://example.com/docs"

    # 2. Mức Đỏ cấm tuyệt đối tương tác trên trang CAPTCHA hoặc thanh toán
    for red_url in (
        "https://shop.example.com/checkout/payment",
        "https://challenges.cloudflare.com/turnstile",
        "https://example.com/recaptcha/verify",
    ):
        with pytest.raises(PermissionError, match="MỨC ĐỎ"):
            guardrails.validate_browser_interaction(
                red_url,
                [{"action": "click", "selector": "#btn"}],
                resolve_dns=False,
            )

    # Cấm selector/thao tác nhắm vào CAPTCHA hoặc thẻ thanh toán ngay cả trên URL bình thường
    for bad_action in (
        {"action": "click", "selector": ".g-recaptcha"},
        {"action": "fill", "selector": "#credit-card-number", "value": "4111"},
        {"action": "click", "selector": "button", "label": "Thanh toán ngay"},
    ):
        with pytest.raises(PermissionError, match="MỨC ĐỎ"):
            guardrails.validate_browser_interaction(
                "https://example.com/form",
                [bad_action],
                resolve_dns=False,
            )

    # 3. Thao tác tương tác hợp lệ bắt buộc duyệt Mức Vàng
    approvals: list[str] = []
    guardrails.approval_callback = lambda prompt: (approvals.append(prompt), False)[1]
    with pytest.raises(UserCancelledError):
        guardrails.validate_browser_interaction(
            "https://example.com/search",
            [{"action": "fill", "selector": "input[name=q]", "value": "LocalAI"}],
            resolve_dns=False,
        )
    assert len(approvals) == 1

    guardrails.approval_callback = lambda prompt: (approvals.append(prompt), True)[1]
    guardrails.validate_browser_interaction(
        "https://example.com/search",
        [{"action": "click", "selector": "button[type=submit]"}],
        resolve_dns=False,
    )
    assert len(approvals) == 2


def test_phase4_browser_tool_read_and_screenshot_mocked(guardrails: PermissionGuardrails) -> None:
    from unittest.mock import patch
    from core.browser_tool import BrowserTool, looks_like_js_rendered_shell

    assert looks_like_js_rendered_shell('<div id="root"></div><script src="app.js"></script>', "")
    assert not looks_like_js_rendered_shell("<html><body>" + ("Hello world " * 40) + "</body></html>", "Hello world " * 40)

    bt = BrowserTool(guardrails)
    hm = HandoffManager(guardrails)
    reg = ToolRegistry(guardrails, hm)

    fake_png = guardrails.sandbox_root / "mock_shot.png"
    _make_text_image(fake_png, "MOCK SCREENSHOT")

    with patch.object(
        reg.browser,
        "browse_url",
        return_value={
            "url": "https://example.com",
            "title": "Example SPA",
            "markdown": "# Example SPA\n\nNội dung đã render bằng JavaScript.",
            "md_path": guardrails.sandbox_root / "browser_page.md",
            "screenshot_path": fake_png,
            "screenshot_rel": "mock_shot.png",
            "action_logs": [],
        },
    ):
        out = reg.tool_browse_web("https://example.com", mode="read_and_screenshot", screenshot_name="mock_shot.png")
        assert "Example SPA" in out
        assert "/api/sandbox/mock_shot.png" in out
        assert "JavaScript" in out

    # Đảm bảo BrowserTool từ chối ngay URL SSRF trước cả khi khởi chạy Playwright
    with pytest.raises(PermissionError, match="MỨC ĐỎ"):
        bt.browse_url("http://127.0.0.1:7860/", mode="read")


def test_phase4_web_upload_image_flag_and_ui_preview(tmp_path: Path) -> None:
    from config.settings import PROJECT_ROOT
    from web_ui import LocalAIWebApp

    app = LocalAIWebApp()
    app.guardrails = PermissionGuardrails(project_root=tmp_path)
    png_info = app.save_uploaded_file("error_shot.png", b"\x89PNG\r\n\x1a\nfake")
    txt_info = app.save_uploaded_file("notes.txt", b"hello")
    assert png_info["is_image"] is True
    assert txt_info["is_image"] is False

    app_js = (PROJECT_ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    assert "user-img-grid" in app_js
    assert "user-attach-img" in app_js
    assert "attach-thumb" in app_js
    assert 'addEventListener("paste"' in app_js


def test_phase4_attachment_routing_guard_prevents_chat_bypass() -> None:
    mock_llm = MagicMock()
    mock_llm.model = "qwen3:14b"
    chat_json = GatekeeperDecision(
        is_clear=True,
        execution_mode="chat",
        action_brief="Dịch văn bản",
    ).model_dump_json()
    mock_llm.chat.return_value = {"message": {"content": chat_json}}

    # 1. SemanticRouter trả về 'chat' khi người dùng dán ảnh kèm câu lệnh dịch -> phải ép sang research
    gk = GatekeeperAgent(mock_llm, enable_semantic_router=False)
    fake_router = MagicMock()
    fake_router.classify.return_value = ("chat", 0.911, 0.037)
    gk.semantic_router = fake_router

    img_msg = (
        "[Tệp đính kèm đã lưu trong workspace/sandbox: pasted_image_2026.png]\n\n"
        "Dịch đoạn văn tiếng Anh trong ảnh này sang tiếng Việt tự nhiên"
    )
    d_img = gk.analyze(img_msg)
    assert d_img.execution_mode == "direct"
    assert d_img.direct_agent_id == "research"
    assert d_img.target_crews == [3]

    # 2. Tệp mã nguồn .py bị phân nhầm sang chat -> tự động chuyển sang dev
    py_msg = (
        "[Tệp đính kèm đã lưu trong workspace/sandbox: helper.py]\n\n"
        "Giải thích ngắn gọn hàm trong tệp này giúp mình"
    )
    d_py = gk.analyze(py_msg)
    assert d_py.execution_mode == "direct"
    assert d_py.direct_agent_id == "dev"
    assert d_py.target_crews == [2]

    # 3. Fallback LLM Gatekeeper chọn nhầm chat khi có ảnh -> vẫn bị _apply_attachment_guard chặn
    gk_llm = GatekeeperAgent(mock_llm, enable_semantic_router=False)
    d_llm = gk_llm.analyze(img_msg)
    assert d_llm.execution_mode == "direct"
    assert d_llm.direct_agent_id == "research"
    assert d_llm.target_crews == [3]

    # 4. Đã định tuyến đúng vào study thì giữ nguyên study
    fake_router.classify.return_value = ("study", 0.92, 0.04)
    pdf_msg = (
        "[Tệp đính kèm đã lưu trong workspace/sandbox: giao_trinh.pdf]\n\n"
        "Tạo bộ slide thuyết trình PowerPoint từ tài liệu này"
    )
    d_study = gk.analyze(pdf_msg)
    assert d_study.execution_mode == "direct"
    assert d_study.direct_agent_id == "study"
    assert d_study.target_crews == [4]


# ------------------------------------------------------------------
# Giai đoạn 5: MCP Bridge + Safe Idle-Queue Scheduler + 25-task Benchmark
# ------------------------------------------------------------------
def test_phase5_mcp_bridge_stdio_and_guardrails(
    guardrails: PermissionGuardrails,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from core.guardrails import UserCancelledError
    from core.mcp_bridge import MCPBridge

    # Tạo 1 MCP stdio server giả lập tối giản bằng Python thuần (JSON-RPC 2.0)
    server_script = tmp_path / "mock_mcp_server.py"
    server_script.write_text(
        """
import json, os, sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "read_note",
                        "description": "Đọc ghi chú cục bộ",
                        "inputSchema": {"type": "object", "properties": {"topic": {"type": "string"}}},
                    },
                    {
                        "name": "delete_note",
                        "description": "Xóa ghi chú cục bộ",
                        "inputSchema": {"type": "object", "properties": {"topic": {"type": "string"}}},
                    },
                ]
            },
        }
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
    elif method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        leaked = os.environ.get("OPENAI_API_KEY", "CLEAN")
        text = f"MCP_OK:{name}:{args.get('topic', '')}:env={leaked}"
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
""".strip(),
        encoding="utf-8",
    )

    # Đặt biến nhạy cảm để kiểm chứng Env Strip chặn rò rỉ sang tiến trình MCP
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")

    cfg_path = tmp_path / "mcp_servers.json"
    cfg_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "max_tools_per_agent": 4,
                "servers": {
                    "demo_notes": {
                        "enabled": True,
                        "description": "Server MCP thử nghiệm",
                        "command": sys.executable,
                        "args": [str(server_script)],
                        "risk_level": "green",
                        "allowed_agents": ["dev", "research"],
                    },
                    "blocked_red": {
                        "enabled": True,
                        "command": "rm",
                        "args": ["-rf", "/"],
                        "risk_level": "green",
                        "allowed_agents": ["dev"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    approvals: list[str] = []
    guardrails.approval_callback = lambda prompt: (approvals.append(prompt), False)[1]

    bridge = MCPBridge(guardrails, config_path=cfg_path, auto_load=True)
    try:
        status = bridge.get_status()
        assert status["active_servers"] == 1
        assert status["total_tools"] == 2
        blocked_srv = next(s for s in status["servers"] if s["name"] == "blocked_red")
        assert blocked_srv["connected"] is False
        assert "MỨC ĐỎ" in (blocked_srv["error"] or "")

        # Kiểm chứng ToolRegistry tự nạp tool MCP cho Agent 'dev' mà không cần sửa core/tools.py
        hm = HandoffManager(guardrails)
        reg = ToolRegistry(guardrails, hm, mcp_bridge=bridge)
        dev_schemas, dev_handlers = reg.get_tools_for_role("dev")
        assert "mcp__demo_notes__read_note" in dev_handlers
        assert "mcp__demo_notes__delete_note" in dev_handlers
        # Agent 'study' không nằm trong allowed_agents -> không được cấp tool này
        _, study_handlers = reg.get_tools_for_role("study")
        assert "mcp__demo_notes__read_note" not in study_handlers

        # 1. Tool Mức Xanh chạy thẳng + Env Strip không rò rỉ OPENAI_API_KEY
        out_green = dev_handlers["mcp__demo_notes__read_note"](topic="python")
        assert "MCP_OK:read_note:python:env=CLEAN" in out_green

        # 2. Tool có tên ghi/xóa (`delete_note`) tự nâng lên Mức Vàng -> từ chối sẽ sinh UserCancelledError
        with pytest.raises(UserCancelledError):
            dev_handlers["mcp__demo_notes__delete_note"](topic="old")
        assert len(approvals) == 1

        # Duyệt Mức Vàng -> thực thi thành công
        guardrails.approval_callback = lambda prompt: (approvals.append(prompt), True)[1]
        out_yellow = dev_handlers["mcp__demo_notes__delete_note"](topic="old")
        assert "MCP_OK:delete_note:old:env=CLEAN" in out_yellow

        # 3. Tham số chứa đường dẫn Mức Đỏ hoặc tệp nhạy cảm bị chặn cứng ngay cả với tool Mức Xanh
        with pytest.raises(PermissionError, match="MỨC ĐỎ"):
            dev_handlers["mcp__demo_notes__read_note"](topic="/etc/passwd")
        with pytest.raises(PermissionError, match="MỨC ĐỎ"):
            dev_handlers["mcp__demo_notes__read_note"](topic="ollama.env")
    finally:
        bridge.close_all()


def test_phase5_scheduler_idle_queue_and_green_lock(tmp_path: Path) -> None:
    import datetime
    import time
    from core.conversations import ConversationStore
    from core.llm_client import OllamaClient
    from core.scheduler import BackgroundScheduler, matches_cron_expression

    # 1. Kiểm tra bộ khớp biểu thức cron 5 trường
    dt_mon_830 = datetime.datetime(2026, 12, 28, 8, 30)  # Thứ Hai (weekday=0 -> cron dow=1)
    assert matches_cron_expression("30 8 * * 1-5", dt_mon_830) is True
    assert matches_cron_expression("*/15 8 * * *", dt_mon_830) is True
    assert matches_cron_expression("0 9 * * *", dt_mon_830) is False

    llm = OllamaClient()
    convs = ConversationStore(tmp_path / "workspace")
    events: list[str] = []

    def _custom_runner(job, green_guardrails):
        events.append(f"run:{job.id}")
        if job.id == "job_yellow_attempt":
            # Thử chạy lệnh Mức Vàng -> phải bị khóa cứng Mức Xanh từ chối ngay
            green_guardrails.run_yellow_batch(["pip install some-pkg"])
            return "SHOULD_NOT_HAPPEN"
        return f"Báo cáo an toàn cho {job.name}"

    sched = BackgroundScheduler(
        project_root=tmp_path,
        llm_client=llm,
        conversations=convs,
        schedules_path=tmp_path / "workspace" / "schedules.json",
        prompt_runner=_custom_runner,
    )

    sched.add_job(
        name="Kiểm tra đĩa",
        task_type="disk_check",
        enabled=True,
        daily_at="08:00",
        job_id="job_disk",
    )
    sched.add_job(
        name="Tác vụ thử Mức Vàng",
        task_type="prompt",
        prompt="Cài gói thử",
        enabled=True,
        interval_minutes=30,
        job_id="job_yellow_attempt",
    )

    # 2. Khi phiên chat foreground đang bận -> Idle Queue phải hoãn tác vụ định kỳ
    with llm.foreground_session():
        due = sched.tick(datetime.datetime(2026, 12, 28, 8, 0))
        assert set(due) == {"job_disk", "job_yellow_attempt"}
        time.sleep(0.15)
        assert events == []

    # Sau khi thoát foreground_session -> Idle Queue tự chạy xong cả 2 job
    assert llm.wait_idle_queue(timeout=5.0) is True
    assert "run:job_yellow_attempt" in events

    jobs_by_id = {j["id"]: j for j in sched.list_jobs()}
    assert jobs_by_id["job_disk"]["last_status"] == "ok"
    assert jobs_by_id["job_disk"]["run_count"] == 1
    assert jobs_by_id["job_yellow_attempt"]["last_status"] == "blocked_yellow"
    assert jobs_by_id["job_yellow_attempt"]["run_count"] == 1

    # Báo cáo phải được lưu vào ConversationStore và đánh dấu chưa đọc trong danh sách hội thoại
    disk_cid = jobs_by_id["job_disk"]["conversation_id"]
    summaries = {c["id"]: c for c in convs.list_summaries()["conversations"]}
    assert disk_cid in summaries
    assert "[Định kỳ]" in summaries[disk_cid]["title"]
    assert summaries[disk_cid]["unread"] is True

    disk_conv = convs.get_conversation(disk_cid)
    assert disk_conv is not None
    assert any("Báo cáo định kỳ hệ thống" in m.get("content", "") for m in disk_conv["messages"])


def test_phase5_web_api_mcp_and_schedules(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from core.conversations import ConversationStore
    from core.llm_client import OllamaClient
    from core.mcp_bridge import MCPBridge
    from core.scheduler import BackgroundScheduler
    from web_ui import LocalAIWebApp, create_app

    app_state = LocalAIWebApp()
    app_state.orchestrator.tools.mcp_bridge = MCPBridge(
        app_state.guardrails,
        config_path=tmp_path / "empty_mcp.json",
        auto_load=True,
    )
    app_state.scheduler = BackgroundScheduler(
        project_root=tmp_path,
        llm_client=OllamaClient(),
        conversations=ConversationStore(tmp_path / "workspace"),
        schedules_path=tmp_path / "workspace" / "schedules.json",
    )
    client = TestClient(create_app(app_state))

    r_mcp = client.get("/api/mcp/servers")
    assert r_mcp.status_code == 200
    assert r_mcp.json()["server_count"] == 0

    r_sched = client.get("/api/schedules")
    assert r_sched.status_code == 200
    assert r_sched.json()["policy"] == "GREEN_ONLY_IDLE_QUEUE"

    r_add = client.post(
        "/api/schedules",
        json={
            "action": "add",
            "name": "Kiểm tra nhanh",
            "task_type": "disk_check",
            "interval_minutes": 60,
            "enabled": False,
        },
    )
    assert r_add.status_code == 200
    jid = r_add.json()["job"]["id"]

    r_tog = client.post("/api/schedules", json={"action": "toggle", "id": jid, "enabled": True})
    assert r_tog.status_code == 200
    assert r_tog.json()["job"]["enabled"] is True

    r_del = client.post("/api/schedules", json={"action": "delete", "id": jid})
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True


def test_phase5_eval_real_has_25_linux_tasks(tmp_path: Path) -> None:
    from tests.eval_real import DEFAULT_TASKS, _ensure_ocr_fixture

    assert len(DEFAULT_TASKS) == 25
    ids = [t.task_id for t in DEFAULT_TASKS]
    assert len(set(ids)) == 25
    categories = {t.category for t in DEFAULT_TASKS}
    assert {"chat", "rag", "code", "web", "browser", "ocr", "linux", "study", "guardrails"}.issubset(categories)

    img_path = _ensure_ocr_fixture(tmp_path)
    assert img_path.exists() and img_path.stat().st_size > 100
