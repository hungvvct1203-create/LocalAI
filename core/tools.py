from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Callable

import requests

from core.browser_tool import BrowserTool, looks_like_js_rendered_shell
from core.guardrails import PermissionGuardrails, RiskLevel
from core.handoff import HandoffManager
from core.mcp_bridge import MCPBridge
from core.rag import IMAGE_EXTENSIONS, LocalKnowledgeRAG, extract_pdf_text_with_ocr, ocr_image_file

# Tối đa 7 tool/agent trong ma trận (Research có 6 tool thường dùng + write_handoff_brief chỉ bật khi chain)
MAX_TOOLS_PER_AGENT = 7

# Bí danh tương thích ngược cho các mã vai trò cũ (1A..4B) -> 4 Agent đơn tinh gọn
LEGACY_ROLE_TOOL_ALIASES: dict[str, str] = {
    "1A": "sysadmin",
    "1B": "sysadmin",
    "2A": "dev",
    "2B": "dev",
    "2C": "dev",
    "3A": "research",
    "3B": "research",
    "3C": "research",
    "4A": "study",
    "4B": "study",
}


class ToolRegistry:
    """Kho công cụ có kiểm duyệt Guardrails và bảng phân bổ phẳng ≤ 6 tool cho 4 Agent hiện hành."""

    def __init__(
        self,
        guardrails: PermissionGuardrails,
        handoff: HandoffManager,
        rag: LocalKnowledgeRAG | None = None,
        mcp_bridge: MCPBridge | None = None,
    ) -> None:
        self.guardrails = guardrails
        self.handoff = handoff
        self.rag = rag
        self.browser = BrowserTool(guardrails)
        self.mcp_bridge = mcp_bridge if mcp_bridge is not None else MCPBridge(guardrails, auto_load=True)
        self._schemas: dict[str, dict[str, Any]] = {}
        self._handlers: dict[str, Callable[..., Any]] = {}
        self._register_all_tools()

    def _register(self, name: str, description: str, parameters: dict[str, Any], handler: Callable[..., Any]) -> None:
        self._schemas[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        self._handlers[name] = handler

    def get_tools_for_role(self, role_id: str) -> tuple[list[dict[str, Any]], dict[str, Callable[..., Any]]]:
        canonical = LEGACY_ROLE_TOOL_ALIASES.get(role_id.upper(), role_id.lower())
        role_tool_names = ROLE_TOOL_MATRIX.get(canonical, [])
        if len(role_tool_names) > MAX_TOOLS_PER_AGENT:
            raise RuntimeError(
                f"Vi phạm thiết kế: Vai trò {canonical} có {len(role_tool_names)} tool (> {MAX_TOOLS_PER_AGENT})."
            )
        schemas = [self._schemas[n] for n in role_tool_names]
        handlers = {n: self._handlers[n] for n in role_tool_names}
        if self.mcp_bridge is not None:
            mcp_schemas, mcp_handlers = self.mcp_bridge.get_tools_for_role(canonical)
            for sc in mcp_schemas:
                tname = sc.get("function", {}).get("name")
                if tname and tname not in handlers:
                    schemas.append(sc)
                    handlers[tname] = mcp_handlers[tname]
        return schemas, handlers

    def registered_tool_names(self) -> set[str]:
        """Trả về tập tên toàn bộ công cụ đang đăng ký cho LLM (gồm cả plugin MCP đang bật)."""
        names = set(self._schemas.keys())
        if self.mcp_bridge is not None:
            for srv in self.mcp_bridge.get_status().get("servers", []):
                for t in srv.get("tools", []):
                    if t.get("name"):
                        names.add(str(t["name"]))
        return names

    # ------------------------------------------------------------------
    # Tool definitions (mọi thao tác đều đi qua Guardrails)
    # ------------------------------------------------------------------
    def _register_all_tools(self) -> None:
        self._register(
            name="read_file",
            description=(
                "Đọc tệp văn bản trong workspace/ có phân trang (mặc định 150 dòng, tối đa 200 dòng/lần) "
                "hoặc lọc tìm dòng theo từ khóa `keyword` cho tài liệu dài."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Đường dẫn tệp trong workspace/"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer"},
                    "keyword": {"type": "string", "description": "Từ khóa tùy chọn để tìm nhanh vị trí dòng"},
                },
                "required": ["path"],
            },
            handler=self.tool_read_file,
        )

        self._register(
            name="list_dir",
            description="Liệt kê danh sách tệp và thư mục con (chỉ đọc) trong workspace/.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "workspace/sandbox"},
                },
            },
            handler=self.tool_list_dir,
        )

        self._register(
            name="write_sandbox_file",
            description=(
                "Tạo hoặc ghi đè tệp bên trong workspace/sandbox/ (qua Path Traversal Guard; "
                "tự động chụp Git Auto-Snapshot ở tầng code trước khi ghi đè tệp đã tồn tại)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "relative_path": {"type": "string", "description": "Đường dẫn tương đối trong workspace/sandbox/"},
                    "content": {"type": "string", "description": "Nội dung cần ghi"},
                },
                "required": ["relative_path", "content"],
            },
            handler=self.tool_write_sandbox_file,
        )

        self._register(
            name="sys_info_readonly",
            description="Khảo sát thông tin máy chỉ đọc (OS, Python, danh sách gói hệ thống/pip).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "enum": ["os", "python", "winget_list", "packages", "pip_list"],
                        "default": "os",
                    }
                },
            },
            handler=self.tool_sys_info_readonly,
        )

        self._register(
            name="find_windows_app",
            description=(
                "Tìm đường dẫn hoặc launcher thật của phần mềm đã cài trên máy (đa nền tảng). "
                "Trên Linux: quét /usr/share/applications/*.desktop, ~/.local/share/applications, Flatpak, Snap và PATH. "
                "Trên Windows: quét Desktop, Start Menu, AppData\\Local\\Programs, Registry App Paths và PATH. "
                "BẮT BUỘC gọi công cụ này trước khi mở bất kỳ phần mềm nào trên máy."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Tên phần mềm cần tìm, ví dụ: 'chrome', 'firefox', 'code', 'arduino', 'vlc'",
                    }
                },
                "required": ["app_name"],
            },
            handler=self.tool_find_windows_app,
        )

        self._register(
            name="run_yellow_batch",
            description="Chạy chuỗi lệnh setup Bash/PowerShell/CLI theo cơ chế Duyệt theo lô (Mức Vàng). Dừng ngay nếu 1 lệnh lỗi.",
            parameters={
                "type": "object",
                "properties": {
                    "commands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Danh sách các lệnh cần thực thi theo thứ tự",
                    }
                },
                "required": ["commands"],
            },
            handler=self.tool_run_yellow_batch,
        )

        self._register(
            name="run_sandbox_python",
            description=(
                "Chạy script Python trong workspace/sandbox/ (Mức Xanh tự tước API key; "
                "nếu script gọi API ngoài như Telegram/Google Sheets sẽ tự dừng xin duyệt Mức Vàng)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "script_path": {"type": "string", "description": "Đường dẫn script .py trong sandbox/"},
                },
                "required": ["script_path"],
            },
            handler=self.tool_run_sandbox_python,
        )

        self._register(
            name="web_search",
            description="Tìm kiếm thông tin web qua DuckDuckGo (trả về tiêu đề, URL gốc, đoạn trích để bám nguồn).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            handler=self.tool_web_search,
        )

        self._register(
            name="convert_doc_to_md",
            description=(
                "Trích xuất trực tiếp nội dung từ link YouTube (tiêu đề, mô tả, toàn bộ phụ đề), "
                "link trang web http(s):// (tự fallback Playwright nếu là trang JS/SPA), "
                "ảnh chụp màn hình/hóa đơn (PNG/JPG/WEBP qua OCR CPU 0 MB VRAM), "
                "hoặc tệp tài liệu (PDF chữ & PDF bản scan tự OCR, DOCX, HTML) trong workspace/ sang Markdown sạch."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source_path": {
                        "type": "string",
                        "description": "Link YouTube, URL http(s):// hoặc đường dẫn tệp (PDF/ảnh/DOCX) trong workspace/",
                    },
                    "output_md_name": {
                        "type": "string",
                        "default": "extracted_content.md",
                        "description": "Tên tệp .md lưu tạm trong sandbox/ (mặc định extracted_content.md)",
                    },
                },
                "required": ["source_path"],
            },
            handler=self.tool_convert_doc_to_md,
        )

        self._register(
            name="browse_web",
            description=(
                "Mở trang web động (JavaScript/SPA) bằng trình duyệt Playwright Chromium headless: "
                "đọc nội dung đã render JS (`mode='read'`), chụp ảnh trang web lưu vào workspace/sandbox/ (`mode='screenshot'` hoặc `'read_and_screenshot'`), "
                "hoặc tương tác click/điền form (`mode='interact'` — bắt buộc hiện thẻ duyệt Mức Vàng, tự chặn SSRF, CAPTCHA và trang thanh toán)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Địa chỉ http:// hoặc https:// công khai"},
                    "mode": {
                        "type": "string",
                        "enum": ["read", "screenshot", "read_and_screenshot", "interact"],
                        "default": "read",
                    },
                    "screenshot_name": {
                        "type": "string",
                        "description": "Tên tệp ảnh PNG lưu trong sandbox/ (tùy chọn, ví dụ: 'trang_chu.png')",
                    },
                    "full_page": {"type": "boolean", "default": False},
                    "actions": {
                        "type": "array",
                        "description": "Danh sách thao tác cho mode='interact': [{action: 'click'|'fill'|'press'|'select', selector: '...', value: '...'}]",
                        "items": {"type": "object"},
                    },
                },
                "required": ["url"],
            },
            handler=self.tool_browse_web,
        )

        self._register(
            name="write_handoff_brief",
            description="Ghi tệp bàn giao workspace/handoff/brief.md (dưới 1.500 từ) hoặc tệp dữ liệu thô cho tổ chạy sau.",
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "default": "brief.md"},
                    "content": {"type": "string"},
                },
                "required": ["content"],
            },
            handler=self.tool_write_handoff_brief,
        )

        self._register(
            name="build_slides_from_json",
            description="Đóng gói JSON cấu trúc slide (title, slides[{title, bullets, notes}]) vào template .pptx chuẩn (không cấp Terminal).",
            parameters={
                "type": "object",
                "properties": {
                    "json_path": {"type": "string", "description": "Đường dẫn tệp JSON mô tả slide trong sandbox/"},
                    "template_name": {"type": "string", "default": "default_template.pptx"},
                    "output_name": {"type": "string", "default": "presentation.pptx"},
                },
                "required": ["json_path"],
            },
            handler=self.tool_build_slides_from_json,
        )

        self._register(
            name="convert_marp_to_slides",
            description="Chuyển tệp Markdown chuẩn Marp trong sandbox/ sang .pptx hoặc .pdf qua marp-cli nếu có.",
            parameters={
                "type": "object",
                "properties": {
                    "md_path": {"type": "string"},
                    "format": {"type": "string", "enum": ["pptx", "pdf"], "default": "pdf"},
                },
                "required": ["md_path"],
            },
            handler=self.tool_convert_marp_to_slides,
        )

        self._register(
            name="search_knowledge_base",
            description=(
                "Truy xuất chủ động Kho tri thức cá nhân cục bộ (Local Hybrid RAG: BM25 + Multilingual E5 + Reranker). "
                "CHỈ gọi khi cần tra cứu tài liệu người dùng đã nạp, quy định, ghi chú, báo cáo hoặc mã nguồn nội bộ."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Câu hỏi hoặc từ khóa cần tra cứu trong kho tri thức"},
                    "top_k": {"type": "integer", "default": 4},
                },
                "required": ["query"],
            },
            handler=self.tool_search_knowledge_base,
        )

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def tool_read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
        keyword: str | None = None,
    ) -> str:
        resolved = self.guardrails.assert_readable_path(path)
        if resolved.exists() and resolved.is_file() and resolved.suffix.lower() in IMAGE_EXTENSIONS:
            ocr_text = ocr_image_file(resolved)
            if not ocr_text:
                return f"[OCR CPU — 0 MB VRAM] Không nhận diện được văn bản trong ảnh {resolved.name}."
            return f"[Nội dung bóc chữ OCR CPU (0 MB VRAM) từ ảnh {resolved.name}]:\n\n{ocr_text}"
        return self.guardrails.read_file_paginated(
            path,
            start_line=start_line,
            end_line=end_line,
            keyword=keyword,
        )

    def tool_list_dir(self, path: str = "workspace/sandbox") -> str:
        resolved = self.guardrails.assert_readable_path(path)
        if not resolved.exists() or not resolved.is_dir():
            return f"Không tìm thấy thư mục: {resolved}"
        items = sorted(resolved.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        lines = [f"[{'DIR' if p.is_dir() else 'FILE'}] {p.name}" for p in items[:100]]
        return "\n".join(lines) if lines else "(Thư mục trống)"

    def tool_write_sandbox_file(self, relative_path: str, content: str) -> str:
        target, snap_note = self.guardrails.write_sandbox_file_guarded(relative_path, content)
        if snap_note:
            return f"Đã ghi tệp an toàn trong sandbox: {target} | Auto-Snapshot: {snap_note}"
        return f"Đã ghi tệp an toàn trong sandbox: {target}"

    def tool_sys_info_readonly(self, query: str = "os") -> str:
        if query == "os":
            return json.dumps(
                {
                    "system": platform.system(),
                    "release": platform.release(),
                    "version": platform.version(),
                    "machine": platform.machine(),
                    "python": sys.version,
                    "python_executable": sys.executable,
                },
                ensure_ascii=False,
            )
        if query == "python":
            res = subprocess.run(
                [sys.executable, "--version"],
                cwd=str(self.guardrails.sandbox_root),
                env=self.guardrails.build_sanitized_env(),
                capture_output=True,
                text=True,
                timeout=15,
            )
            out = self.guardrails.truncate_terminal_output((res.stdout or res.stderr).strip())
            return out or f"Python {sys.version}"
        if query in ("winget_list", "packages"):
            if sys.platform == "win32":
                res = self.guardrails.run_sandbox_command("winget list")
                return res.stdout_truncated or res.stderr_truncated
            sections: list[str] = []
            clean_env = self.guardrails.build_sanitized_env()
            for label, cmd in (
                ("Flatpak", ["flatpak", "list", "--app", "--columns=name,application"]),
                ("Snap", ["snap", "list"]),
                ("DPKG", ["dpkg-query", "-W", "-f=${Package}\t${Version}\n"]),
            ):
                if shutil.which(cmd[0]):
                    try:
                        proc = subprocess.run(cmd, env=clean_env, capture_output=True, text=True, timeout=20)
                        if proc.returncode == 0 and proc.stdout.strip():
                            text = self.guardrails.truncate_terminal_output(proc.stdout.strip())
                            sections.append(f"=== {label} ===\n{text}")
                    except Exception:
                        continue
            return "\n\n".join(sections) if sections else "Không tìm thấy dữ liệu gói phần mềm trên Linux."
        if query == "pip_list":
            res = subprocess.run(
                [sys.executable, "-m", "pip", "list"],
                cwd=str(self.guardrails.sandbox_root),
                env=self.guardrails.build_sanitized_env(),
                capture_output=True,
                text=True,
                timeout=30,
            )
            return self.guardrails.truncate_terminal_output(res.stdout or res.stderr)
        return "Không tìm thấy dữ liệu xác thực"

    @staticmethod
    def _parse_desktop_entry(desktop_path: Path) -> tuple[str, str, bool]:
        """Đọc Name, Exec, NoDisplay từ tệp .desktop trên Linux."""
        name = desktop_path.stem
        exec_cmd = ""
        no_display = False
        in_main = False
        try:
            for raw_line in desktop_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("["):
                    in_main = line == "[Desktop Entry]"
                    continue
                if not in_main or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k == "Name" and name == desktop_path.stem:
                    name = v
                elif k == "Exec" and not exec_cmd:
                    exec_cmd = v
                elif k == "NoDisplay":
                    no_display = v.lower() == "true"
        except OSError:
            pass
        return name, exec_cmd, no_display

    def _find_linux_app(self, app_name: str, tokens: list[str]) -> str:
        needle = app_name.strip().lower()

        def _matches(label: str) -> bool:
            low = label.lower()
            return needle in low or (bool(tokens) and all(tok in low for tok in tokens))

        found: list[str] = []
        seen: set[str] = set()

        def _add(kind: str, entry: str) -> None:
            key = entry.lower()
            if key not in seen:
                seen.add(key)
                found.append(f"[{kind}] {entry}")

        # 1. Quét *.desktop chuẩn Linux (system, user, Flatpak, Snap)
        desktop_dirs = [
            Path("/usr/share/applications"),
            Path("/usr/local/share/applications"),
            Path.home() / ".local" / "share" / "applications",
            Path("/var/lib/flatpak/exports/share/applications"),
            Path.home() / ".local" / "share" / "flatpak" / "exports" / "share" / "applications",
            Path("/var/lib/snapd/desktop/applications"),
        ]
        for root in desktop_dirs:
            try:
                if not root.exists():
                    continue
                for p in sorted(root.glob("*.desktop")):
                    name, exec_cmd, _no_display = self._parse_desktop_entry(p)
                    if _matches(f"{p.stem} {name} {exec_cmd}"):
                        detail = f"{name} -> {p}"
                        if exec_cmd:
                            detail += f" (Exec: {exec_cmd})"
                        _add("Desktop", detail)
                        if len(found) >= 12:
                            break
            except OSError:
                continue

        clean_env = self.guardrails.build_sanitized_env()

        # 2. Quét ứng dụng Flatpak
        if shutil.which("flatpak"):
            try:
                proc = subprocess.run(
                    ["flatpak", "list", "--app", "--columns=name,application"],
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if proc.returncode == 0:
                    for line in proc.stdout.splitlines():
                        parts = [c.strip() for c in line.split("\t") if c.strip()]
                        if parts and _matches(" ".join(parts)):
                            label = f"{parts[0]} ({parts[1]})" if len(parts) > 1 else parts[0]
                            _add("Flatpak", label)
            except Exception:
                pass

        # 3. Quét ứng dụng Snap
        if shutil.which("snap"):
            try:
                proc = subprocess.run(
                    ["snap", "list"],
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if proc.returncode == 0:
                    for line in proc.stdout.splitlines()[1:]:
                        cols = line.split()
                        if cols and _matches(cols[0]):
                            _add("Snap", cols[0])
            except Exception:
                pass

        # 4. Quét PATH
        which_hit = shutil.which(needle)
        if which_hit:
            _add("PATH", which_hit)

        if not found:
            return f"Không tìm thấy phần mềm '{app_name}' cài đặt trên máy."
        return "\n".join(found[:10])

    def tool_find_windows_app(self, app_name: str) -> str:
        """Quét chỉ-đọc các vị trí thật trên máy (Linux .desktop/Flatpak/Snap/PATH hoặc Windows .lnk/.exe/Registry)."""
        needle = app_name.strip().lower()
        if not needle:
            return "Tên ứng dụng trống."
        tokens = [t for t in needle.replace("-", " ").replace("_", " ").split() if t]

        if sys.platform != "win32":
            return self._find_linux_app(app_name, tokens)

        def _matches(label: str) -> bool:
            low = label.lower()
            return needle in low or (bool(tokens) and all(tok in low for tok in tokens))

        found: list[str] = []
        seen: set[str] = set()

        def _add(kind: str, path_str: str) -> None:
            key = path_str.lower()
            if key not in seen:
                seen.add(key)
                found.append(f"[{kind}] {path_str}")

        # 1. Quét Shortcut trên Desktop & Start Menu (ưu tiên cao nhất vì giữ đúng tham số người dùng ghim)
        shortcut_roots = [
            Path(os.environ.get("USERPROFILE", "")) / "Desktop",
            Path(os.environ.get("PUBLIC", "C:\\Users\\Public")) / "Desktop",
            Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("PROGRAMDATA", "C:\\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        for root in shortcut_roots:
            try:
                if not root.exists():
                    continue
                for p in root.rglob("*"):
                    if p.suffix.lower() in {".lnk", ".url", ".exe"} and _matches(p.stem):
                        _add("Shortcut/App", str(p))
                        if len(found) >= 12:
                            break
            except OSError:
                continue

        # 2. Quét %LOCALAPPDATA%\Programs và ổ D:\ (1-2 cấp thư mục)
        program_roots = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google",
            Path(os.environ.get("PROGRAMFILES", "C:\\Program Files")),
            Path(os.environ.get("PROGRAMFILES(X86)", "C:\\Program Files (x86)")),
            Path("D:\\"),
        ]
        for root in program_roots:
            try:
                if not root.exists():
                    continue
                for sub in root.iterdir():
                    if not sub.is_dir():
                        if sub.suffix.lower() == ".exe" and _matches(sub.stem):
                            _add("Executable", str(sub))
                        continue
                    if _matches(sub.name):
                        for exe in sub.glob("*.exe"):
                            if "unins" not in exe.stem.lower():
                                _add("Executable", str(exe))
            except OSError:
                continue

        # 3. Quét Windows Registry App Paths & PATH
        if sys.platform == "win32":
            import winreg

            reg_key_path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
            for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                try:
                    with winreg.OpenKey(hive, reg_key_path) as base_key:
                        idx = 0
                        while True:
                            try:
                                sub_name = winreg.EnumKey(base_key, idx)
                                idx += 1
                            except OSError:
                                break
                            if _matches(sub_name):
                                try:
                                    with winreg.OpenKey(base_key, sub_name) as sk:
                                        val, _ = winreg.QueryValueEx(sk, "")
                                        if val and Path(str(val).strip('"')).exists():
                                            _add("Registry AppPath", str(val).strip('"'))
                                except OSError:
                                    pass
                except OSError:
                    pass

        which_hit = shutil.which(needle)
        if which_hit:
            _add("PATH", which_hit)

        if not found:
            return f"Không tìm thấy phần mềm '{app_name}' cài đặt trên máy."
        return "\n".join(found[:10])

    def tool_run_yellow_batch(self, commands: list[str]) -> str:
        results = self.guardrails.run_yellow_batch(commands)
        summary = []
        for r in results:
            summary.append(
                f"CMD: {r.command}\nEXIT: {r.returncode}\nSTDOUT:\n{r.stdout_truncated}\n"
                f"STDERR:\n{r.stderr_truncated}\nLOG: {r.full_log_path}"
            )
        return "\n---\n".join(summary) if summary else "Không có lệnh nào được chạy."

    def tool_run_sandbox_python(self, script_path: str) -> str:
        res = self.guardrails.run_sandbox_python_script(script_path, python_executable=sys.executable)
        return (
            f"RISK: {res.risk_level.value}\nEXIT: {res.returncode}\n"
            f"STDOUT:\n{res.stdout_truncated}\nSTDERR:\n{res.stderr_truncated}\nLOG: {res.full_log_path}"
        )

    def tool_run_sandbox_pytest(self, target: str = ".") -> str:
        resolved = self.guardrails.assert_in_sandbox(target)
        res = self.guardrails._execute_and_log(
            [sys.executable, "-m", "pytest", str(resolved)],
            cwd=self.guardrails.sandbox_root,
            env=self.guardrails.build_sanitized_env(),
            risk=RiskLevel.GREEN,
            timeout_sec=120,
            use_shell=False,
        )
        return (
            f"EXIT: {res.returncode}\nSTDOUT:\n{res.stdout_truncated}\n"
            f"STDERR:\n{res.stderr_truncated}\nLOG: {res.full_log_path}"
        )

    def tool_web_search(self, query: str, max_results: int = 5) -> str:
        try:
            try:
                from ddgs import DDGS  # type: ignore
            except ImportError:
                from duckduckgo_search import DDGS  # type: ignore

            limit = min(int(max_results or 5), 8)
            ddgs = DDGS()
            results: list[dict[str, Any]] = []

            # Ưu tiên backend duckduckgo (URL gốc sạch), tự fallback sang auto nếu bị giới hạn
            cleaned = query.replace('"', "").strip()
            attempts = [
                (query, "vn-vi", "duckduckgo"),
                (cleaned, "vn-vi", "duckduckgo"),
                (cleaned, "vn-vi", "auto"),
                (cleaned, "wt-wt", "auto"),
            ]
            seen_attempts: set[tuple[str, str, str]] = set()
            for q_try, reg, bkend in attempts:
                if not q_try or (q_try, reg, bkend) in seen_attempts:
                    continue
                seen_attempts.add((q_try, reg, bkend))
                try:
                    results = list(ddgs.text(q_try, region=reg, backend=bkend, max_results=limit))
                    if results:
                        break
                except Exception:
                    continue

            if not results:
                return (
                    f"Chưa có kết quả cho truy vấn '{query}'. "
                    "Hãy gọi lại `web_search` với cụm từ khóa ngắn hơn (3-5 từ chính, bỏ ngày/năm hoặc từ thừa)."
                )
            lines = []
            for idx, r in enumerate(results, start=1):
                lines.append(
                    f"{idx}. {r.get('title', '')}\n   URL: {r.get('href', '')}\n   Trích đoạn: {r.get('body', '')}"
                )
            return "\n".join(lines)
        except ImportError:
            return "Không tìm thấy dữ liệu xác thực (chưa cài gói ddgs)."
        except Exception as exc:
            return f"Không tìm thấy dữ liệu xác thực (lỗi tìm kiếm: {exc})."

    @staticmethod
    def _extract_youtube_video_id(url: str) -> str | None:
        parsed = urllib.parse.urlparse(url.strip())
        host = (parsed.hostname or "").lower()
        if host in {"youtu.be", "www.youtu.be"}:
            vid = parsed.path.lstrip("/").split("/")[0]
            return vid if re.match(r"^[\w-]{8,15}$", vid) else None
        if "youtube.com" in host:
            if parsed.path == "/watch":
                qs = urllib.parse.parse_qs(parsed.query)
                vid = (qs.get("v") or [""])[0]
                return vid if re.match(r"^[\w-]{8,15}$", vid) else None
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in {"shorts", "live", "embed", "v"}:
                vid = parts[1]
                return vid if re.match(r"^[\w-]{8,15}$", vid) else None
        return None

    @classmethod
    def _extract_youtube_markdown(cls, url: str, video_id: str) -> str:
        header_lines = [f"# Nguồn Video YouTube: https://youtu.be/{video_id}", f"- URL gốc: {url}"]
        description = ""
        chapters_lines: list[str] = []

        # 1. Lấy tiêu đề, kênh, thời lượng, chương mục và mô tả qua yt-dlp
        try:
            import yt_dlp  # type: ignore

            ydl_opts = {"quiet": True, "no_warnings": True, "skip_download": True}
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False) or {}
            title = info.get("title")
            uploader = info.get("uploader") or info.get("channel")
            duration = info.get("duration")
            if title:
                header_lines[0] = f"# Video YouTube: {title}"
            if uploader:
                header_lines.append(f"- Kênh: {uploader}")
            if duration:
                mins, secs = divmod(int(duration), 60)
                header_lines.append(f"- Thời lượng: {mins} phút {secs:02d} giây")
            description = (info.get("description") or "").strip()
            for ch in info.get("chapters") or []:
                st = int(ch.get("start_time") or 0)
                cm, cs = divmod(st, 60)
                chapters_lines.append(f"- [{cm:02d}:{cs:02d}] {ch.get('title', '')}")
        except Exception:
            pass

        # 2. Lấy toàn bộ phụ đề / lời thoại (ưu tiên Tiếng Việt -> Tiếng Anh -> ngôn ngữ gốc)
        transcript_blocks: list[str] = []
        transcript_lang = ""
        try:
            from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore

            yt_api = YouTubeTranscriptApi()
            t_list = yt_api.list(video_id)
            chosen = None
            for pref in ("vi", "en"):
                for item in t_list:
                    if item.language_code == pref or item.language_code.startswith(pref + "-"):
                        chosen = item
                        break
                if chosen is not None:
                    break
            if chosen is None:
                for item in t_list:
                    chosen = item
                    break
            if chosen is not None:
                transcript_lang = f"{chosen.language} ({chosen.language_code})"
                fetched = chosen.fetch()
                bucket: list[str] = []
                bucket_start = 0
                for snippet in fetched:
                    txt = getattr(snippet, "text", "") if not isinstance(snippet, dict) else snippet.get("text", "")
                    st = float(
                        getattr(snippet, "start", 0.0) if not isinstance(snippet, dict) else snippet.get("start", 0.0)
                    )
                    clean_txt = str(txt).replace("\n", " ").strip()
                    if not clean_txt:
                        continue
                    if not bucket:
                        bucket_start = int(st)
                    bucket.append(clean_txt)
                    # Gom mỗi đoạn khoảng ~35-45 giây để dễ đọc, không tốn token dòng lẻ
                    if int(st) - bucket_start >= 40 or sum(len(x) for x in bucket) >= 360:
                        mm, ss = divmod(bucket_start, 60)
                        transcript_blocks.append(f"[{mm:02d}:{ss:02d}] " + " ".join(bucket))
                        bucket = []
                if bucket:
                    mm, ss = divmod(bucket_start, 60)
                    transcript_blocks.append(f"[{mm:02d}:{ss:02d}] " + " ".join(bucket))
        except Exception:
            pass

        sections = ["\n".join(header_lines)]
        if chapters_lines:
            sections.append("## Mục lục / Chapters trong video\n" + "\n".join(chapters_lines))
        if description:
            sections.append("## Mô tả video\n" + description[:3500])
        if transcript_blocks:
            sections.append(f"## Toàn văn lời thoại / Phụ đề ({transcript_lang})\n" + "\n\n".join(transcript_blocks))

        if len(sections) == 1 and not description and not transcript_blocks:
            return ""
        return "\n\n".join(sections)

    @staticmethod
    def _format_extracted_preview(full_md: str, dst: Path, source_label: str, max_chars: int = 13000) -> str:
        total_lines = len(full_md.splitlines())
        if len(full_md) <= max_chars:
            return (
                f"[Đã trích xuất đầy đủ nội dung từ {source_label} -> lưu tại {dst.name} ({total_lines} dòng)]\n\n"
                f"{full_md}"
            )
        preview = full_md[:max_chars]
        shown_lines = len(preview.splitlines())
        return (
            f"[Đã trích xuất {source_label} -> lưu tại {dst.name} (tổng {total_lines} dòng). "
            f"Dưới đây là {shown_lines} dòng đầu; dùng `read_file(path='{dst.name}', start_line={shown_lines + 1})` nếu cần đọc phần còn lại]\n\n"
            f"{preview}\n\n...[Còn tiếp trong {dst.name}]..."
        )

    def tool_convert_doc_to_md(self, source_path: str, output_md_name: str = "extracted_content.md") -> str:
        safe_out_name = (output_md_name or "extracted_content.md").strip()
        if not safe_out_name.lower().endswith(".md"):
            safe_out_name += ".md"
        dst = self.guardrails.assert_in_sandbox(safe_out_name)
        dst.parent.mkdir(parents=True, exist_ok=True)

        # Trường hợp 1: URL (hỗ trợ chuyên biệt cho YouTube + mọi trang web bài viết)
        if source_path.strip().lower().startswith(("http://", "https://")):
            url = source_path.strip()
            yt_id = self._extract_youtube_video_id(url)
            if yt_id:
                yt_out = (
                    f"youtube_{yt_id}.md"
                    if safe_out_name == "extracted_content.md"
                    else safe_out_name
                )
                dst = self.guardrails.assert_in_sandbox(yt_out)
                yt_md = self._extract_youtube_markdown(url, yt_id)
                if not yt_md.strip():
                    return f"Không tìm thấy dữ liệu xác thực (video YouTube {yt_id} không có phụ đề hoặc bị khóa)."
                dst.write_text(yt_md, encoding="utf-8")
                return self._format_extracted_preview(yt_md, dst, f"YouTube ({yt_id})")

            # Kiểm tra SSRF trước khi tải URL
            self.guardrails.validate_browser_url(url, interactive=False)
            try:
                resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
                resp.raise_for_status()
                from bs4 import BeautifulSoup  # type: ignore
                from markdownify import markdownify as md_conv  # type: ignore

                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                body_md = md_conv(str(soup)).strip()
                if not body_md or looks_like_js_rendered_shell(resp.text, body_md):
                    # Tự động chuyển sang Playwright Chromium cho trang SPA/JS
                    b_res = self.browser.browse_url(url, mode="read", output_md_name=safe_out_name)
                    b_md = b_res.get("markdown", "")
                    if b_md.strip():
                        b_dst = b_res.get("md_path") or dst
                        return self._format_extracted_preview(b_md, b_dst, f"{url} (Playwright JS)")
                if not body_md:
                    return "Không tìm thấy dữ liệu xác thực"
                full_md = f"<!-- Nguồn gốc: {url} -->\n\n{body_md}"
                dst.write_text(full_md, encoding="utf-8")
                return self._format_extracted_preview(full_md, dst, url)
            except PermissionError:
                raise
            except Exception as exc:
                # Thử dự phòng bằng Playwright nếu requests bị chặn (403/JS challenge)
                try:
                    b_res = self.browser.browse_url(url, mode="read", output_md_name=safe_out_name)
                    b_md = b_res.get("markdown", "")
                    if b_md.strip():
                        b_dst = b_res.get("md_path") or dst
                        return self._format_extracted_preview(b_md, b_dst, f"{url} (Playwright JS)")
                except PermissionError:
                    raise
                except Exception:
                    pass
                return f"Không tìm thấy dữ liệu xác thực (không tải được {url}: {exc})"

        # Trường hợp 2: Tệp cục bộ trong workspace/ (hỗ trợ ảnh OCR & PDF bản scan OCR CPU 0 MB VRAM)
        src = self.guardrails.assert_readable_path(source_path)
        ext = src.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            text = ocr_image_file(src)
            if not text.strip():
                return f"Không nhận diện được văn bản trong ảnh {src.name} (OCR CPU)."
            full_doc_md = f"<!-- Nguồn ảnh (OCR CPU — 0 MB VRAM): {src.name} -->\n\n{text}"
            dst.write_text(full_doc_md, encoding="utf-8")
            return self._format_extracted_preview(full_doc_md, dst, f"Ảnh OCR ({src.name})")

        if ext == ".pdf":
            text = extract_pdf_text_with_ocr(src)
        else:
            try:
                from markitdown import MarkItDown  # type: ignore

                md = MarkItDown()
                result = md.convert(str(src))
                text = result.text_content or ""
            except Exception:
                text = src.read_text(encoding="utf-8", errors="replace")

        if not text.strip():
            return "Không tìm thấy dữ liệu xác thực"
        full_doc_md = f"<!-- Nguồn tệp gốc: {src.name} -->\n\n{text}"
        dst.write_text(full_doc_md, encoding="utf-8")
        return self._format_extracted_preview(full_doc_md, dst, src.name)

    def tool_browse_web(
        self,
        url: str,
        mode: str = "read",
        screenshot_name: str = "",
        full_page: bool = False,
        actions: list[dict[str, Any]] | None = None,
    ) -> str:
        res = self.browser.browse_url(
            url=url,
            mode=mode,
            screenshot_name=screenshot_name,
            full_page=full_page,
            actions=actions,
        )
        parts: list[str] = []
        if res.get("title"):
            parts.append(f"Tiêu đề trang: {res['title']} ({res['url']})")
        if res.get("action_logs"):
            parts.append("Thao tác đã thực hiện:\n- " + "\n- ".join(res["action_logs"]))
        if res.get("screenshot_rel"):
            parts.append(
                f"Đã chụp ảnh trang web lưu tại: workspace/sandbox/{res['screenshot_rel']} "
                f"(hiển thị trực tiếp: /api/sandbox/{res['screenshot_rel']})"
            )
        md = res.get("markdown", "")
        if md and mode != "screenshot":
            md_path = res.get("md_path") or self.guardrails.assert_in_sandbox("browser_page.md")
            parts.append(self._format_extracted_preview(md, md_path, f"Playwright ({res['url']})"))
        return "\n\n".join(parts) if parts else "Đã mở trang web nhưng không có nội dung văn bản."

    def tool_write_handoff_brief(self, content: str, filename: str = "brief.md") -> str:
        saved = self.handoff.write_raw_file(filename, content)
        return f"Đã lưu tệp bàn giao tại: {saved}"

    def tool_build_slides_from_json(
        self,
        json_path: str,
        template_name: str = "default_template.pptx",
        output_name: str = "presentation.pptx",
    ) -> str:
        """Đóng gói JSON slide thành bản thuyết trình .pptx 16:9 thiết kế hiện đại, rõ nét (không cấp Terminal)."""
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.util import Inches, Pt

        src_json = self.guardrails.assert_readable_path(json_path)
        data = json.loads(src_json.read_text(encoding="utf-8"))

        template_path = (self.guardrails.templates_root / template_name).resolve()
        if not template_path.is_relative_to(self.guardrails.templates_root):
            raise PermissionError("Template phải nằm trong workspace/templates/.")

        prs = Presentation(str(template_path)) if template_path.exists() else Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)
        blank_layout = prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[-1]

        navy_dark = RGBColor(20, 27, 36)
        cobalt = RGBColor(27, 86, 214)
        slate_bg = RGBColor(244, 246, 250)
        card_white = RGBColor(255, 255, 255)
        slate_muted = RGBColor(100, 116, 139)
        white = RGBColor(255, 255, 255)
        border_light = RGBColor(213, 220, 230)

        slides_data = list(data.get("slides") or [])
        total_content = len(slides_data)

        # 1. Trang bìa (Cover Slide) nền Navy hiện đại
        if data.get("title"):
            cover = prs.slides.add_slide(blank_layout)
            bg = cover.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
            bg.fill.solid()
            bg.fill.fore_color.rgb = navy_dark
            bg.line.fill.background()

            bar = cover.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(2.25), Inches(1.1), Inches(0.08))
            bar.fill.solid()
            bar.fill.fore_color.rgb = cobalt
            bar.line.fill.background()

            tb = cover.shapes.add_textbox(Inches(1.0), Inches(2.55), Inches(11.2), Inches(2.2))
            tf = tb.text_frame
            tf.word_wrap = True
            p_title = tf.paragraphs[0]
            p_title.text = str(data["title"])
            p_title.font.name = "Segoe UI"
            p_title.font.size = Pt(38)
            p_title.font.bold = True
            p_title.font.color.rgb = white

            if data.get("subtitle"):
                p_sub = tf.add_paragraph()
                p_sub.space_before = Pt(16)
                p_sub.text = str(data["subtitle"])
                p_sub.font.name = "Segoe UI"
                p_sub.font.size = Pt(19)
                p_sub.font.color.rgb = RGBColor(186, 200, 218)

        # 2. Các trang nội dung (Content Slides)
        for slide_idx, item in enumerate(slides_data, start=1):
            slide = prs.slides.add_slide(blank_layout)
            bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
            bg.fill.solid()
            bg.fill.fore_color.rgb = slate_bg
            bg.line.fill.background()

            top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, Inches(0.1))
            top_bar.fill.solid()
            top_bar.fill.fore_color.rgb = cobalt
            top_bar.line.fill.background()

            head_box = slide.shapes.add_textbox(Inches(0.85), Inches(0.5), Inches(11.6), Inches(0.95))
            htf = head_box.text_frame
            htf.word_wrap = True
            hp = htf.paragraphs[0]
            hp.text = str(item.get("title", ""))
            hp.font.name = "Segoe UI"
            hp.font.size = Pt(26)
            hp.font.bold = True
            hp.font.color.rgb = navy_dark

            card = slide.shapes.add_shape(
                MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(1.6), Inches(11.63), Inches(5.15)
            )
            card.fill.solid()
            card.fill.fore_color.rgb = card_white
            card.line.color.rgb = border_light
            card.line.width = Pt(1)

            body_box = slide.shapes.add_textbox(Inches(1.2), Inches(1.9), Inches(10.9), Inches(4.6))
            btf = body_box.text_frame
            btf.word_wrap = True
            bullets = item.get("bullets") or []
            for b_idx, bullet in enumerate(bullets):
                bp = btf.paragraphs[0] if b_idx == 0 else btf.add_paragraph()
                bp.text = f"▪  {bullet}"
                bp.space_after = Pt(14)
                bp.font.name = "Segoe UI"
                bp.font.size = Pt(18)
                bp.font.color.rgb = navy_dark

            foot_box = slide.shapes.add_textbox(Inches(10.5), Inches(6.9), Inches(2.0), Inches(0.4))
            fp = foot_box.text_frame.paragraphs[0]
            fp.text = f"Trang {slide_idx} / {total_content}"
            fp.font.name = "Segoe UI"
            fp.font.size = Pt(11)
            fp.font.color.rgb = slate_muted

            if item.get("notes"):
                slide.notes_slide.notes_text_frame.text = str(item["notes"])

        if not output_name.lower().endswith(".pptx"):
            output_name = f"{output_name}.pptx"
        out_path = self.guardrails.assert_in_sandbox(output_name)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        prs.save(str(out_path))
        rel = out_path.relative_to(self.guardrails.sandbox_root).as_posix()
        return f"Đã xuất tệp thuyết trình .pptx thành công tại: {out_path} (tải trực tiếp: /api/sandbox/{rel})"

    def tool_convert_marp_to_slides(
        self,
        md_path: str,
        format: str | None = None,
        output_format: str = "pdf",
    ) -> str:
        chosen_fmt = (format or output_format or "pdf").lower()
        src_md = self.guardrails.assert_in_sandbox(md_path)
        ext = "pptx" if chosen_fmt == "pptx" else "pdf"
        out_path = src_md.with_suffix(f".{ext}")
        env = self.guardrails.build_sanitized_env()
        try:
            proc = subprocess.run(
                ["marp", str(src_md), f"--{ext}", "-o", str(out_path)],
                cwd=str(self.guardrails.sandbox_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                return f"Lỗi marp-cli: {self.guardrails.truncate_terminal_output(proc.stderr)}"
            return f"Đã xuất slide Marp tại: {out_path}"
        except FileNotFoundError:
            return "Không tìm thấy marp-cli trên máy. Hãy dùng tool build_slides_from_json để xuất .pptx."


    def tool_search_knowledge_base(self, query: str, top_k: int = 4) -> str:
        if self.rag is None:
            return "Kho tri thức cá nhân (RAG) chưa được khởi tạo."
        if not self.rag.list_documents():
            return "Kho tri thức cá nhân hiện chưa có tài liệu nào."
        limit = max(1, min(int(top_k or 4), 8))
        ctx = self.rag.format_rag_context(query, top_k=limit)
        return ctx if ctx else f"Không tìm thấy đoạn tri thức nào đủ độ tin cậy cho truy vấn: '{query}'."


# Ma trận công cụ phẳng cho 4 Agent đơn tinh gọn (tối đa 6 công cụ thiết yếu/Agent để giảm token prefill).
# - Đã gỡ công cụ thừa `git_auto_snapshot` (vì `write_sandbox_file` đã tự chụp Git snapshot ở tầng code).
# - Đã gán `convert_marp_to_slides` cho `study` (StudyAgent tuyệt đối không có quyền Terminal).
# - `DevCrew` chạy pytest trực tiếp ở tầng Python (0ms LLM) nên không cần cấp tool `run_sandbox_pytest` cho LLM.
ROLE_TOOL_MATRIX: dict[str, list[str]] = {
    "sysadmin": [
        "read_file",
        "list_dir",
        "sys_info_readonly",
        "find_windows_app",
        "web_search",
        "run_yellow_batch",
    ],
    "dev": [
        "read_file",
        "list_dir",
        "write_sandbox_file",
        "run_sandbox_python",
        "web_search",
        "search_knowledge_base",
    ],
    "research": [
        "web_search",
        "convert_doc_to_md",
        "browse_web",
        "read_file",
        "write_sandbox_file",
        "run_sandbox_python",
        "write_handoff_brief",
    ],
    "study": [
        "read_file",
        "convert_doc_to_md",
        "write_sandbox_file",
        "build_slides_from_json",
        "convert_marp_to_slides",
        "search_knowledge_base",
    ],
}
