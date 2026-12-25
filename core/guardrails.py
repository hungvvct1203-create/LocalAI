from __future__ import annotations

import datetime
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from config.settings import PROJECT_ROOT, load_guardrails_policy


class RiskLevel(str, Enum):
    GREEN = "GREEN"    # Tự động chạy sau khi duyệt Lớp 1
    YELLOW = "YELLOW"  # Dừng lần 2 chờ xác nhận OK (hỗ trợ Batch Approval)
    RED = "RED"        # Cấm cứng trong mã nguồn Python


class UserCancelledError(PermissionError):
    """Ngoại lệ khi người dùng chủ động bấm Bỏ qua / Hủy lệnh Mức Vàng (dừng ngay không lặp LLM)."""


@dataclass
class CommandResult:
    command: str
    returncode: int
    stdout_truncated: str
    stderr_truncated: str
    full_log_path: Path
    risk_level: RiskLevel


class PermissionGuardrails:
    """Lớp 3 — Bộ Khóa An Toàn bằng mã nguồn Python (không phụ thuộc prompt LLM).

    Cài đặt đầy đủ:
    1. Path Traversal Guard (`Path.resolve().is_relative_to()`) + khóa đọc trong `workspace/`
    2. Phân loại 3 mức Xanh / Vàng / Đỏ + phát hiện script gọi API ngoài (Telegram/Sheets)
    3. Tước biến môi trường nhạy cảm (Env Strip) khi chạy sandbox/pytest
    4. Auto Snapshot Git tự động ở tầng code trước khi ghi đè tệp trong dự án có Git
    5. Hard Truncation cho output Terminal (60-80 dòng cuối + dòng lỗi) và File Reader phân trang / tìm theo từ khóa
    6. Batch Approval cho chuỗi lệnh Mức Vàng (ngắt ngay khi có mã lỗi != 0)
    """

    def __init__(
        self,
        project_root: Path | None = None,
        policy: dict | None = None,
        approval_callback: Callable[[str], bool] | None = None,
    ) -> None:
        self.project_root = (project_root or PROJECT_ROOT).resolve()
        self.policy = policy or load_guardrails_policy()
        self.approval_callback = approval_callback or self._default_cli_approval

        paths_cfg = self.policy["paths"]
        self.workspace_root = (
            self.project_root / paths_cfg.get("workspace_root", "workspace")
        ).resolve()
        self.sandbox_root = (self.project_root / paths_cfg["sandbox_root"]).resolve()
        self.handoff_root = (self.project_root / paths_cfg["handoff_root"]).resolve()
        self.templates_root = (self.project_root / paths_cfg["templates_root"]).resolve()
        self.logs_root = (self.project_root / paths_cfg["logs_root"]).resolve()

        for directory in (
            self.workspace_root,
            self.sandbox_root,
            self.handoff_root,
            self.templates_root,
            self.logs_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        trunc = self.policy["truncation"]
        self.terminal_max_tail_lines: int = int(trunc.get("terminal_max_tail_lines", 70))
        self.terminal_error_keywords: list[str] = list(trunc.get("terminal_error_keywords", []))
        self.file_reader_default_lines: int = int(trunc.get("file_reader_default_lines", 150))
        self.file_reader_max_lines: int = int(trunc.get("file_reader_max_lines", 200))

        self._red_patterns = [
            re.compile(p) for p in self.policy["red_level"]["blocked_command_patterns"]
        ]
        self._red_path_prefixes = [
            p.lower() for p in self.policy["red_level"]["blocked_path_prefixes"]
        ]
        self._sensitive_filenames = {
            name.lower() for name in self.policy["red_level"].get("sensitive_filenames", [])
        }
        self._green_allowlist = [
            cmd.lower().strip() for cmd in self.policy["green_level"]["command_allowlist"]
        ]
        self._strip_env_patterns = [
            pat.upper() for pat in self.policy["green_level"]["strip_env_patterns"]
        ]
        self._external_api_indicators = [
            ind.lower()
            for ind in self.policy.get("yellow_level", {}).get("external_api_indicators", [])
        ]
        browser_cfg = self.policy.get("browser_security", {})
        self._browser_allowed_schemes = {
            s.lower() for s in browser_cfg.get("allowed_schemes", ["http", "https"])
        }
        self._browser_blocked_hosts = {
            h.lower() for h in browser_cfg.get("blocked_hosts", ["localhost", "localhost.localdomain"])
        }
        self._browser_blocked_url_patterns = [
            re.compile(p) for p in browser_cfg.get("blocked_url_patterns", [])
        ]
        self._browser_blocked_interaction_patterns = [
            re.compile(p) for p in browser_cfg.get("blocked_interaction_patterns", [])
        ]
        self._bwrap_usable: bool | None = None

    # ------------------------------------------------------------------
    # 1. Path Traversal Guard
    # ------------------------------------------------------------------
    @staticmethod
    def _is_windows_drive_path(path_str: str) -> bool:
        return bool(re.match(r"^[a-zA-Z]:[\\/]", path_str.strip()))

    def assert_in_sandbox(self, target_path: str | Path) -> Path:
        raw_str = str(target_path)
        if self._is_windows_drive_path(raw_str) and os.name != "nt":
            raise PermissionError(f"Bị chặn: Đường dẫn tuyệt đối ngoài sandbox ({raw_str})")
        candidate = Path(target_path)
        if not candidate.is_absolute():
            # Chấp nhận cả "foo.py" lẫn "workspace/sandbox/foo.py"
            parts = candidate.parts
            if len(parts) >= 2 and parts[0].lower() == "workspace" and parts[1].lower() == "sandbox":
                candidate = self.project_root / candidate
            else:
                candidate = self.sandbox_root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.sandbox_root):
            raise PermissionError(f"Bị chặn: Đường dẫn nằm ngoài sandbox ({resolved})")
        return resolved

    def assert_in_handoff(self, target_path: str | Path) -> Path:
        raw_str = str(target_path)
        if self._is_windows_drive_path(raw_str) and os.name != "nt":
            raise PermissionError(f"Bị chặn: Đường dẫn tuyệt đối ngoài handoff ({raw_str})")
        candidate = Path(target_path)
        if not candidate.is_absolute():
            parts = candidate.parts
            if len(parts) >= 2 and parts[0].lower() == "workspace" and parts[1].lower() == "handoff":
                candidate = self.project_root / candidate
            else:
                candidate = self.handoff_root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.handoff_root):
            raise PermissionError(f"Bị chặn: Đường dẫn nằm ngoài handoff ({resolved})")
        return resolved

    def assert_readable_path(self, target_path: str | Path) -> Path:
        """Chỉ cho phép agent đọc bên trong `workspace/` (sandbox, handoff, templates).
        Chặn cứng thư mục hệ thống Mức Đỏ, tệp cấu hình nhạy cảm (.env, ollama.env) và mọi đường dẫn ngoài workspace/.
        """
        raw_str = str(target_path)
        if self._is_windows_drive_path(raw_str) and os.name != "nt":
            raise PermissionError(f"Mức Đỏ — Cấm đọc đường dẫn ngoài workspace/: {raw_str}")
        candidate = Path(target_path)
        if not candidate.is_absolute():
            if candidate.parts and candidate.parts[0].lower() == "workspace":
                candidate = self.project_root / candidate
            elif (self.sandbox_root / candidate).exists():
                candidate = self.sandbox_root / candidate
            else:
                candidate = self.project_root / candidate
        resolved = candidate.resolve()
        lowered = str(resolved).lower()

        for blocked in self._red_path_prefixes:
            b_norm = blocked.rstrip("/\\")
            if lowered == b_norm or lowered.startswith(b_norm + "/") or lowered.startswith(b_norm + "\\"):
                raise PermissionError(f"Mức Đỏ — Cấm đọc thư mục hệ thống: {resolved}")

        if resolved.name.lower() in self._sensitive_filenames:
            raise PermissionError(f"Mức Đỏ — Cấm đọc tệp cấu hình nhạy cảm: {resolved.name}")

        if not resolved.is_relative_to(self.workspace_root):
            raise PermissionError(f"Bị chặn: Chỉ được phép đọc dữ liệu trong workspace/ ({resolved})")
        return resolved

    # ------------------------------------------------------------------
    # 2. Phân loại lệnh Mức Xanh / Vàng / Đỏ & Phát hiện API ngoài
    # ------------------------------------------------------------------
    def classify_command(self, command: str) -> RiskLevel:
        cmd = command.strip()
        if not cmd:
            raise ValueError("Lệnh rỗng không hợp lệ.")

        for pattern in self._red_patterns:
            if pattern.search(cmd):
                return RiskLevel.RED

        has_shell_metachars = any(tok in cmd for tok in ("&&", "||", ";", "|", ">", "<", "`", "$("))
        lowered = cmd.lower()
        if not has_shell_metachars:
            for allowed in self._green_allowlist:
                if lowered == allowed or lowered.startswith(allowed + " "):
                    return RiskLevel.GREEN

        return RiskLevel.YELLOW

    def detect_external_api_calls(self, code_text: str) -> list[str]:
        """Phát hiện script Python có gọi API ghi ra ngoài (Telegram, Google Sheets, SMTP, Webhook...)."""
        lowered = code_text.lower()
        return [ind for ind in self._external_api_indicators if ind in lowered]

    # ------------------------------------------------------------------
    # 2b. Khóa an toàn Trình duyệt Playwright (SSRF + CAPTCHA/Payment + Mức Vàng)
    # ------------------------------------------------------------------
    @staticmethod
    def _is_unsafe_ip(ip_str: str) -> bool:
        try:
            ip_obj = ipaddress.ip_address(ip_str.strip("[]"))
        except ValueError:
            return False
        return (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        )

    def validate_browser_url(self, url: str, interactive: bool = False, resolve_dns: bool = True) -> str:
        """Kiểm duyệt URL trình duyệt:
        - Mức Đỏ (chặn cứng): scheme ngoài http/https (`file://`, `javascript:`, ...),
          IP nội bộ / loopback / link-local (`127.0.0.1`, `192.168.x.x`, `10.x.x.x`, `169.254.x.x`, `::1`),
          host nội bộ (`localhost`, `*.local`, `*.internal`), và trang CAPTCHA / thanh toán.
        - Đọc & chụp màn hình URL công khai hợp lệ -> Mức Xanh.
        """
        raw = (url or "").strip()
        if not raw:
            raise PermissionError("MỨC ĐỎ — URL trống không hợp lệ.")
        parsed = urllib.parse.urlparse(raw)
        scheme = (parsed.scheme or "").lower()
        if scheme not in self._browser_allowed_schemes:
            self._audit_log("blocked_browser_scheme", {"url": raw, "scheme": scheme})
            raise PermissionError(
                f"MỨC ĐỎ — Chặn giao thức trình duyệt không an toàn '{scheme}://' (chỉ cho phép http/https)."
            )

        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not host:
            raise PermissionError(f"MỨC ĐỎ — URL không có tên miền hợp lệ: {raw}")

        if (
            host in self._browser_blocked_hosts
            or host.endswith(".local")
            or host.endswith(".internal")
            or host.endswith(".localhost")
        ):
            self._audit_log("blocked_browser_ssrf", {"url": raw, "host": host})
            raise PermissionError(
                f"MỨC ĐỎ — Chặn SSRF: Không được phép truy cập địa chỉ nội bộ '{host}'."
            )

        # Kiểm tra IP trực tiếp (IPv4 / IPv6)
        if self._is_unsafe_ip(host):
            self._audit_log("blocked_browser_ssrf", {"url": raw, "ip": host})
            raise PermissionError(
                f"MỨC ĐỎ — Chặn SSRF: Không được phép truy cập IP nội bộ/loopback '{host}'."
            )

        # Phân giải DNS để chặn tên miền trỏ về IP nội bộ (chống DNS rebinding)
        if resolve_dns:
            try:
                infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
                for info in infos:
                    ip_addr = info[4][0]
                    if self._is_unsafe_ip(ip_addr):
                        self._audit_log("blocked_browser_ssrf_dns", {"url": raw, "host": host, "resolved_ip": ip_addr})
                        raise PermissionError(
                            f"MỨC ĐỎ — Chặn SSRF: Tên miền '{host}' trỏ về IP nội bộ '{ip_addr}'."
                        )
            except socket.gaierror:
                # Nếu không phân giải được (vd: chạy offline / mock test) thì không chặn nhầm ở bước DNS
                pass

        # Cấm tuyệt đối trang CAPTCHA hoặc trang thanh toán khi tương tác (và cảnh báo chặn URL thanh toán/CAPTCHA)
        if interactive:
            for pat in self._browser_blocked_url_patterns:
                if pat.search(raw):
                    self._audit_log("blocked_browser_red_url", {"url": raw})
                    raise PermissionError(
                        f"MỨC ĐỎ — Cấm tuyệt đối tương tác trên trang CAPTCHA hoặc trang thanh toán: {raw}"
                    )
        return raw

    def validate_browser_interaction(
        self,
        url: str,
        actions: list[dict],
        resolve_dns: bool = True,
    ) -> None:
        """Kiểm duyệt thao tác tương tác trên web (click/điền form):
        - Mức Đỏ: Cấm tuyệt đối vượt CAPTCHA hoặc thao tác thanh toán / nhập thẻ.
        - Mức Vàng: Bắt buộc hiện thẻ duyệt xác nhận trên Web UI trước khi chạy.
        """
        safe_url = self.validate_browser_url(url, interactive=True, resolve_dns=resolve_dns)
        if not actions:
            raise ValueError("Danh sách thao tác tương tác trình duyệt trống.")

        preview_lines: list[str] = [f"Trình duyệt tương tác tại: {safe_url}"]
        for idx, act in enumerate(actions, start=1):
            action_type = str(act.get("action") or act.get("type") or "").strip().lower()
            selector = str(act.get("selector") or "").strip()
            value = str(act.get("value") or act.get("text") or "").strip()
            label = str(act.get("label") or "").strip()

            combined = f"{action_type} {selector} {value} {label}"
            for pat in self._browser_blocked_interaction_patterns:
                if pat.search(combined):
                    self._audit_log(
                        "blocked_browser_red_action",
                        {"url": safe_url, "action": act},
                    )
                    raise PermissionError(
                        f"MỨC ĐỎ — Cấm tuyệt đối thao tác vượt CAPTCHA hoặc thanh toán: {selector or label or action_type}"
                    )

            detail = f"[{action_type}] selector='{selector}'"
            if value:
                detail += f" value='{value[:80]}'"
            preview_lines.append(f"Bước {idx}: {detail}")

        approved = self.request_approval(
            preview_lines,
            context="Thao tác tương tác Trình duyệt Playwright (Mức Vàng)",
        )
        if not approved:
            raise UserCancelledError("Người dùng đã từ chối thao tác tương tác trình duyệt (Mức Vàng).")

    # ------------------------------------------------------------------
    # 2c. Khóa an toàn Plugin MCP (Stdio Server & Tool Call)
    # ------------------------------------------------------------------
    def _contains_sensitive_or_red_path(self, text: str) -> str | None:
        raw = (text or "").strip()
        if not raw:
            return None
        lowered = raw.lower()
        for pat in self._red_patterns:
            if pat.search(raw):
                return f"khớp mẫu lệnh Mức Đỏ ({pat.pattern})"
        for blocked in self._red_path_prefixes:
            b_norm = blocked.rstrip("/\\")
            if re.search(rf"(?:^|[\s\"'=:,;]){re.escape(b_norm)}(?:[/\\]|$|[\s\"',;])", lowered):
                return f"truy cập thư mục hệ thống Mức Đỏ ({blocked})"
        for sensitive in self._sensitive_filenames:
            if re.search(rf"(?:^|[/\\\s\"'=:,;]){re.escape(sensitive)}(?:$|[\s\"',;])", lowered):
                return f"truy cập tệp nhạy cảm ({sensitive})"
        return None

    def validate_mcp_server_launch(
        self,
        server_name: str,
        command: str,
        args: list[str] | None = None,
    ) -> None:
        """Kiểm duyệt lệnh khởi chạy tiến trình MCP server cục bộ (chặn cứng Mức Đỏ & đường dẫn nhạy cảm)."""
        full_cmd = " ".join([command.strip(), *(str(a) for a in (args or []))]).strip()
        if not full_cmd:
            raise PermissionError(f"MỨC ĐỎ — Lệnh khởi chạy MCP server '{server_name}' rỗng.")
        if self.classify_command(full_cmd) == RiskLevel.RED:
            self._audit_log("blocked_mcp_server_red", {"server": server_name, "command": full_cmd})
            raise PermissionError(
                f"MỨC ĐỎ — Cấm khởi chạy MCP server '{server_name}' vì lệnh nằm trong danh sách cấm: {full_cmd}"
            )
        for token in [command, *(str(a) for a in (args or []))]:
            reason = self._contains_sensitive_or_red_path(token)
            if reason:
                self._audit_log("blocked_mcp_server_arg", {"server": server_name, "arg": token, "reason": reason})
                raise PermissionError(
                    f"MỨC ĐỎ — Cấm tham số MCP server '{server_name}' ({reason}): {token}"
                )

    def validate_mcp_tool_call(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict | None = None,
        risk_level: RiskLevel = RiskLevel.YELLOW,
    ) -> None:
        """Kiểm duyệt mọi lượt gọi công cụ MCP ra ngoài:
        - Mức Đỏ: Chặn cứng nếu risk_level=RED hoặc tham số chứa lệnh/đường dẫn nhạy cảm.
        - Mức Vàng: Bắt buộc xác nhận người dùng qua approval_callback (Web UI / CLI).
        - Mức Xanh: Cho phép chạy tự động và ghi audit log.
        """
        args_dict = dict(arguments or {})
        serialized = json.dumps(args_dict, ensure_ascii=False, sort_keys=True)

        if risk_level == RiskLevel.RED:
            self._audit_log(
                "blocked_mcp_tool_red",
                {"server": server_name, "tool": tool_name, "arguments": serialized[:300]},
            )
            raise PermissionError(
                f"MỨC ĐỎ — Công cụ MCP '{server_name}.{tool_name}' bị cấm thực thi."
            )

        reason = self._contains_sensitive_or_red_path(serialized)
        if reason:
            self._audit_log(
                "blocked_mcp_tool_red_args",
                {"server": server_name, "tool": tool_name, "reason": reason, "arguments": serialized[:300]},
            )
            raise PermissionError(
                f"MỨC ĐỎ — Tham số công cụ MCP '{server_name}.{tool_name}' bị chặn ({reason})."
            )

        if risk_level == RiskLevel.YELLOW:
            preview = f"MCP [{server_name}] {tool_name}({serialized[:220]})"
            approved = self.request_approval(
                [preview],
                context=f"Gọi công cụ MCP ngoài ({server_name})",
            )
            if not approved:
                self._audit_log(
                    "denied_mcp_tool_yellow",
                    {"server": server_name, "tool": tool_name, "arguments": serialized[:300]},
                )
                raise UserCancelledError(
                    f"Người dùng đã từ chối gọi công cụ MCP Mức Vàng: {server_name}.{tool_name}"
                )

        self._audit_log(
            "allowed_mcp_tool",
            {
                "server": server_name,
                "tool": tool_name,
                "risk_level": risk_level.value,
                "arguments": serialized[:300],
            },
        )

    # ------------------------------------------------------------------
    # 3. Tước biến môi trường nhạy cảm (Env Strip)
    # ------------------------------------------------------------------
    def build_sanitized_env(self, base_env: dict[str, str] | None = None) -> dict[str, str]:
        """Tước toàn bộ biến môi trường chứa token/API key thật khi chạy pytest/sandbox Mức Xanh."""
        source = dict(os.environ if base_env is None else base_env)
        sanitized: dict[str, str] = {}
        for key, value in source.items():
            upper_key = key.upper()
            if any(pat in upper_key for pat in self._strip_env_patterns):
                continue
            sanitized[key] = value
        return sanitized

    # ------------------------------------------------------------------
    # 4. Hard Truncation (Terminal + File Reader phân trang / từ khóa)
    # ------------------------------------------------------------------
    def truncate_terminal_output(self, text: str) -> str:
        """Giữ tối đa 60-80 dòng cuối kèm mọi dòng chứa Error/Exception/Traceback."""
        if not text:
            return ""
        lines = text.splitlines()
        max_lines = self.terminal_max_tail_lines
        if len(lines) <= max_lines:
            return text

        tail_start = len(lines) - max_lines
        error_lines: list[str] = []
        for idx, line in enumerate(lines[:tail_start], start=1):
            if any(kw in line for kw in self.terminal_error_keywords):
                error_lines.append(f"[L{idx}] {line}")

        omitted = tail_start - len(error_lines)
        header = [f"... [Đã cắt cụt {omitted} dòng trung gian; xem log đầy đủ trong logs/] ..."]
        if error_lines:
            header.append("--- Các dòng lỗi trích xuất từ phần đầu ---")
            header.extend(error_lines[:30])
            header.append(f"--- {max_lines} dòng cuối ---")
        return "\n".join(header + lines[tail_start:])

    def read_file_paginated(
        self,
        target_path: str | Path,
        start_line: int = 1,
        end_line: int | None = None,
        keyword: str | None = None,
    ) -> str:
        """Đọc file có phân trang bắt buộc (mặc định 150 dòng, tối đa 200 dòng/lần) hoặc lọc theo từ khóa."""
        resolved = self.assert_readable_path(target_path)
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp: {resolved}")

        with resolved.open("r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()

        total = len(all_lines)

        if keyword and keyword.strip():
            kw = keyword.strip().lower()
            matches: list[str] = []
            for idx, line in enumerate(all_lines, start=1):
                if kw in line.lower():
                    matches.append(f"{idx}: {line.rstrip()}")
                    if len(matches) >= self.file_reader_default_lines:
                        break
            if not matches:
                return f"Không tìm thấy từ khóa '{keyword}' trong {resolved.name} (tổng {total} dòng)."
            footer = f"\n[Tìm thấy {len(matches)} dòng khớp '{keyword}' / tổng {total} dòng | File: {resolved.name}]"
            return "\n".join(matches) + footer

        start = max(1, int(start_line))
        if end_line is None:
            end = start + self.file_reader_default_lines - 1
        else:
            end = min(int(end_line), start + self.file_reader_max_lines - 1)
        if end < start:
            end = start

        slice_lines = all_lines[start - 1 : end]
        numbered = [f"{i}: {line.rstrip()}" for i, line in enumerate(slice_lines, start=start)]
        footer = f"\n[Hiển thị dòng {start}-{min(end, total)} / tổng {total} dòng | File: {resolved.name}]"
        return "\n".join(numbered) + footer

    # ------------------------------------------------------------------
    # 5. Auto Snapshot Git + Ghi file Sandbox an toàn ở tầng Code
    # ------------------------------------------------------------------
    def auto_git_snapshot(self, repo_dir: Path | None = None, label: str = "auto-snapshot") -> str:
        """Tự động chạy `git stash push -u -m "auto-snapshot"` nếu thư mục nằm trong Git repo."""
        target = (repo_dir or self.sandbox_root).resolve()
        if not target.is_relative_to(self.sandbox_root):
            raise PermissionError(f"Git snapshot chỉ được phép trong sandbox: {target}")

        check = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(target),
            capture_output=True,
            text=True,
        )
        if check.returncode != 0:
            return "Bỏ qua snapshot: thư mục chưa khởi tạo Git."

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(target),
            capture_output=True,
            text=True,
        )
        if not status.stdout.strip():
            return "Git sạch (không có thay đổi chưa commit cần stash)."

        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        # Tạo stash commit nhưng giữ nguyên working tree bằng `git stash create` + `git stash store`
        # hoặc `git stash push -u` rồi `git stash apply` để không làm mất file agent vừa tạo trước đó!
        res = subprocess.run(
            ["git", "stash", "push", "-u", "-m", f"{label}-{ts}"],
            cwd=str(target),
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            subprocess.run(
                ["git", "stash", "apply", "--quiet"],
                cwd=str(target),
                capture_output=True,
                text=True,
            )
            msg = res.stdout.strip() or f"Đã lưu bản chụp Git {label}-{ts} (có thể hoàn tác qua git stash)"
            self._audit_log("git_snapshot", {"cwd": str(target), "message": msg})
            return msg
        return f"Cảnh báo snapshot: {res.stderr.strip()}"

    def write_sandbox_file_guarded(self, relative_path: str | Path, content: str) -> tuple[Path, str | None]:
        """Ghi file vào sandbox/; nếu ghi đè file đã tồn tại trong Git repo thì TỰ ĐỘNG chụp Git snapshot ở tầng code."""
        target = self.assert_in_sandbox(relative_path)
        snapshot_note: str | None = None
        if target.exists() and target.is_file():
            snapshot_note = self.auto_git_snapshot(target.parent, label=f"auto-snapshot-before-{target.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target, snapshot_note

    # ------------------------------------------------------------------
    # 5b. Cô lập hộp cát cấp nhân Linux bằng Bubblewrap (bwrap)
    # ------------------------------------------------------------------
    def is_bwrap_usable(self) -> bool:
        """Kiểm tra `/usr/bin/bwrap` có sẵn và tạo được namespace trên nhân Linux hiện tại không."""
        if not sys.platform.startswith("linux"):
            return False
        bwrap_bin = shutil.which("bwrap")
        if not bwrap_bin:
            return False
        if self._bwrap_usable is None:
            try:
                probe = subprocess.run(
                    [bwrap_bin, "--unshare-net", "--ro-bind", "/", "/", "--", "/bin/true"],
                    capture_output=True,
                    timeout=3,
                )
                self._bwrap_usable = probe.returncode == 0
            except Exception:
                self._bwrap_usable = False
        return self._bwrap_usable

    def build_bwrap_command(
        self,
        python_executable: str,
        script_path: Path,
        allow_network: bool = False,
    ) -> list[str]:
        """Xây dựng lệnh Bubblewrap nhốt script Python Mức Xanh vào lồng ảo cấp nhân Linux:
        - Tắt hoàn toàn mạng (`--unshare-net`) trừ khi allow_network=True
        - Che kín toàn bộ `/home` bằng `--tmpfs /home` (ngăn đọc trộm `/home/<user>`)
        - Chỉ mount ghi duy nhất `workspace/sandbox/` (`--bind`), các thư mục hệ thống & `.venv` chỉ đọc (`--ro-bind`)
        """
        bwrap_bin = shutil.which("bwrap") or "/usr/bin/bwrap"
        sandbox_str = str(self.sandbox_root)
        script_str = str(script_path.resolve())

        py_path = Path(python_executable)
        py_dir = py_path.parent.resolve()
        py_in_container = str(py_dir / py_path.name)

        cmd: list[str] = [bwrap_bin, "--die-with-parent"]
        if not allow_network:
            cmd.append("--unshare-net")

        cmd.extend(
            [
                "--ro-bind", "/usr", "/usr",
                "--ro-bind-try", "/lib", "/lib",
                "--ro-bind-try", "/lib64", "/lib64",
                "--ro-bind-try", "/bin", "/bin",
                "--ro-bind-try", "/sbin", "/sbin",
                "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
                "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
                "--ro-bind-try", "/etc/ld.so.conf", "/etc/ld.so.conf",
                "--ro-bind-try", "/etc/ld.so.conf.d", "/etc/ld.so.conf.d",
                "--ro-bind-try", "/etc/localtime", "/etc/localtime",
                "--dev", "/dev",
                "--proc", "/proc",
                "--tmpfs", "/tmp",
                "--tmpfs", "/home",
            ]
        )

        # Mount read-only thư mục virtualenv nếu python nằm trong venv (để import thư viện đã cài)
        venv_root = py_dir.parent
        if (venv_root / "pyvenv.cfg").exists():
            venv_str = str(venv_root)
            cmd.extend(["--ro-bind", venv_str, venv_str])

        # Chỉ cho phép ghi duy nhất bên trong workspace/sandbox/
        cmd.extend(
            [
                "--bind", sandbox_str, sandbox_str,
                "--chdir", sandbox_str,
                "--",
                py_in_container,
                script_str,
            ]
        )
        return cmd

    # ------------------------------------------------------------------
    # 6. Thực thi lệnh có kiểm duyệt (Mức Xanh / Mức Vàng / Batch Approval)
    # ------------------------------------------------------------------
    def run_sandbox_command(
        self,
        command: str,
        cwd: Path | None = None,
        timeout_sec: int = 120,
    ) -> CommandResult:
        """Chạy lệnh Mức Xanh với cwd bị khóa chặt trong sandbox/ và tước toàn bộ API key thật."""
        risk = self.classify_command(command)
        if risk == RiskLevel.RED:
            self._audit_log("blocked_red", {"command": command})
            raise PermissionError(f"MỨC ĐỎ — Lệnh bị cấm cứng trong mã nguồn: {command}")

        target_cwd = self.assert_in_sandbox(cwd) if cwd else self.sandbox_root
        if risk == RiskLevel.YELLOW:
            approved = self.request_approval([command], context="Lệnh đơn Mức Vàng")
            if not approved:
                raise UserCancelledError(f"Người dùng từ chối duyệt lệnh Mức Vàng: {command}")

        env = self.build_sanitized_env()
        return self._execute_and_log(command, cwd=target_cwd, env=env, risk=risk, timeout_sec=timeout_sec)

    def run_sandbox_python_script(
        self,
        script_path: str | Path,
        python_executable: str,
        timeout_sec: int = 120,
    ) -> CommandResult:
        """Chạy script .py trong sandbox/:
        - Mặc định Mức Xanh: tước sạch biến môi trường nhạy cảm (API key/token).
        - Nếu mã nguồn có gọi API ngoài (Telegram, Google Sheets, SMTP, Webhook...):
          nâng lên Mức Vàng, bắt buộc người dùng duyệt OK lần 2 mới cho phép chạy!
        - Toàn bộ output đều được lưu vào logs/ và áp dụng Hard Truncation.
        """
        resolved = self.assert_in_sandbox(script_path)
        if resolved.suffix.lower() != ".py":
            raise PermissionError("Chỉ cho phép chạy tệp .py trong sandbox/.")
        if not resolved.exists():
            raise FileNotFoundError(f"Không tìm thấy script: {resolved}")

        code_text = resolved.read_text(encoding="utf-8", errors="replace")
        ext_hits = self.detect_external_api_calls(code_text)

        if ext_hits:
            approved = self.request_approval(
                [f"python \"{resolved.name}\"  [Phát hiện kết nối ngoài: {', '.join(ext_hits)}]"],
                context="Script Python gọi API ngoài (Telegram / Google Sheets / Webhook - Mức Vàng)",
            )
            if not approved:
                raise UserCancelledError(f"Người dùng từ chối chạy script có kết nối ngoài: {resolved.name}")
            env = dict(os.environ)
            risk = RiskLevel.YELLOW
            exec_cmd: list[str] = [python_executable, str(resolved)]
        else:
            env = self.build_sanitized_env()
            risk = RiskLevel.GREEN
            if self.is_bwrap_usable():
                env["HOME"] = "/tmp"
                exec_cmd = self.build_bwrap_command(
                    python_executable=python_executable,
                    script_path=resolved,
                    allow_network=False,
                )
            else:
                exec_cmd = [python_executable, str(resolved)]

        return self._execute_and_log(
            exec_cmd,
            cwd=self.sandbox_root,
            env=env,
            risk=risk,
            timeout_sec=timeout_sec,
            use_shell=False,
        )

    def run_yellow_batch(
        self,
        commands: list[str],
        cwd: Path | None = None,
        timeout_sec: int = 180,
    ) -> list[CommandResult]:
        """Duyệt theo lô (Batch Approval) cho chuỗi lệnh Mức Vàng (Tổ 1 SysExecutor).
        Tự động ngắt chuỗi ngay lập tức nếu bất kỳ lệnh nào trả mã lỗi != 0.
        """
        if not commands:
            return []

        for cmd in commands:
            if self.classify_command(cmd) == RiskLevel.RED:
                self._audit_log("blocked_red_batch", {"command": cmd})
                raise PermissionError(f"MỨC ĐỎ — Cấm cứng lệnh trong lô: {cmd}")

        approved = self.request_approval(commands, context="Duyệt theo lô (Batch Approval - Mức Vàng)")
        if not approved:
            raise UserCancelledError("Người dùng đã hủy lô lệnh Mức Vàng.")

        target_cwd = (cwd or self.sandbox_root).resolve()
        results: list[CommandResult] = []
        for cmd in commands:
            res = self._execute_and_log(
                cmd,
                cwd=target_cwd,
                env=dict(os.environ),
                risk=RiskLevel.YELLOW,
                timeout_sec=timeout_sec,
            )
            results.append(res)
            if res.returncode != 0:
                self._audit_log(
                    "batch_aborted_on_error",
                    {"failed_command": cmd, "returncode": res.returncode},
                )
                break
        return results

    def request_approval(self, commands: list[str], context: str = "") -> bool:
        if len(commands) == 1:
            prompt = f"\n⚡ Sắp chạy trên máy: {commands[0]}"
        else:
            joined = "\n".join(f"   {idx}. {cmd}" for idx, cmd in enumerate(commands, start=1))
            prompt = f"\n⚡ Sắp thực thi {len(commands)} lệnh ({context}):\n{joined}"
        approved = self.approval_callback(prompt)
        self._audit_log(
            "yellow_approval",
            {"context": context, "commands": commands, "approved": approved},
        )
        return approved

    @staticmethod
    def _default_cli_approval(prompt: str) -> bool:
        print(prompt)
        answer = input("   Nhấn Enter (hoặc y/ok) để chạy, gõ n để hủy: ").strip().lower()
        return answer in {"", "y", "yes", "ok", "oke", "okay", "dong y", "đồng ý", "1", "chay", "chạy"}

    def _execute_and_log(
        self,
        command: str | list[str],
        cwd: Path,
        env: dict[str, str],
        risk: RiskLevel,
        timeout_sec: int,
        use_shell: bool = True,
    ) -> CommandResult:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_file = self.logs_root / f"cmd_{ts}.log"
        cmd_display = command if isinstance(command, str) else " ".join(command)

        proc = subprocess.run(
            command,
            shell=use_shell,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )

        full_content = (
            f"TIMESTAMP: {ts}\n"
            f"RISK: {risk.value}\n"
            f"CWD: {cwd}\n"
            f"COMMAND: {cmd_display}\n"
            f"RETURNCODE: {proc.returncode}\n"
            f"--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}\n"
        )
        log_file.write_text(full_content, encoding="utf-8")

        return CommandResult(
            command=cmd_display,
            returncode=proc.returncode,
            stdout_truncated=self.truncate_terminal_output(proc.stdout),
            stderr_truncated=self.truncate_terminal_output(proc.stderr),
            full_log_path=log_file,
            risk_level=risk,
        )

    def _audit_log(self, event: str, payload: dict) -> None:
        audit_file = self.logs_root / "guardrails_audit.jsonl"
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "event": event,
            "payload": payload,
        }
        with audit_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
