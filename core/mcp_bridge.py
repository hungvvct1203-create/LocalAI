from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from config.settings import CONFIG_DIR
from core.guardrails import PermissionGuardrails, RiskLevel

MCP_PROTOCOL_VERSION = "2024-11-05"
DEFAULT_MCP_CONFIG_PATH = CONFIG_DIR / "mcp_servers.json"
DEFAULT_MCP_MAX_OUTPUT_CHARS = 8000

_MUTATING_TOOL_HINT_RE = re.compile(
    r"(?i)(?:^|[_\-\s])(write|delete|remove|drop|insert|update|create|exec|execute|run|shell|"
    r"commit|push|send|post|put|patch|set|modify|append|edit|rename|move|install|uninstall)(?:$|[_\-\s])"
)
_SAFE_IDENT_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _sanitize_ident(raw: str) -> str:
    cleaned = _SAFE_IDENT_RE.sub("_", (raw or "").strip()).strip("_")
    return cleaned or "tool"


def _parse_risk_level(value: str | RiskLevel | None, default: RiskLevel = RiskLevel.YELLOW) -> RiskLevel:
    if isinstance(value, RiskLevel):
        return value
    s = str(value or "").strip().upper()
    if s == "GREEN":
        return RiskLevel.GREEN
    if s == "RED":
        return RiskLevel.RED
    if s == "YELLOW":
        return RiskLevel.YELLOW
    return default


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = False
    description: str = ""
    risk_level: RiskLevel = RiskLevel.YELLOW
    tool_risk_overrides: dict[str, RiskLevel] = field(default_factory=dict)
    allowed_agents: tuple[str, ...] = ("dev", "research")
    timeout_sec: int = 30


@dataclass(frozen=True)
class MCPToolSpec:
    server_name: str
    remote_name: str
    exposed_name: str
    description: str
    input_schema: dict[str, Any]
    risk_level: RiskLevel
    allowed_agents: tuple[str, ...]


class MCPStdioClient:
    """Client JSON-RPC 2.0 chuẩn MCP qua stdio (không cần cài thêm thư viện ngoài)."""

    def __init__(
        self,
        config: MCPServerConfig,
        guardrails: PermissionGuardrails,
    ) -> None:
        self.config = config
        self.guardrails = guardrails
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._reader_thread: threading.Thread | None = None
        self._initialized = False

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        with self._lock:
            if self.is_running() and self._initialized:
                return
            self._close_unlocked()

            self.guardrails.validate_mcp_server_launch(
                self.config.name,
                self.config.command,
                list(self.config.args),
            )

            env = self.guardrails.build_sanitized_env()
            for k, v in self.config.env.items():
                env[str(k)] = str(v)

            cmd = [self.config.command, *self.config.args]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(self.guardrails.project_root),
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            self._pending.clear()
            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                args=(self._proc,),
                name=f"mcp-stdio-{self.config.name}",
                daemon=True,
            )
            self._reader_thread.start()

        # Thực hiện bắt tay MCP initialize bên ngoài lock chính
        self._rpc_request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "LocalAI", "version": "3.5"},
            },
            timeout_sec=self.config.timeout_sec,
        )
        self._send_notification("notifications/initialized", {})
        self._initialized = True

    def _reader_loop(self, proc: subprocess.Popen[str]) -> None:
        stdout = proc.stdout
        if stdout is None:
            return
        try:
            for raw_line in stdout:
                line = raw_line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_id = msg.get("id")
                if msg_id is not None:
                    with self._lock:
                        waiter = self._pending.get(int(msg_id))
                    if waiter is not None:
                        waiter.put(msg)
        except Exception:
            pass
        finally:
            # Đánh thức mọi request đang chờ nếu tiến trình MCP thoát bất ngờ
            with self._lock:
                for waiter in list(self._pending.values()):
                    waiter.put({"error": {"code": -32000, "message": "MCP server đã đóng kết nối."}})

    def _write_json(self, payload: dict[str, Any]) -> None:
        if not self.is_running() or self._proc is None or self._proc.stdin is None:
            raise RuntimeError(f"MCP server '{self.config.name}' chưa chạy.")
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        self._proc.stdin.write(line)
        self._proc.stdin.flush()

    def _send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        with self._lock:
            self._write_json(payload)

    def _rpc_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._pending[req_id] = waiter
            payload: dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
            }
            if params is not None:
                payload["params"] = params
            try:
                self._write_json(payload)
            except Exception:
                self._pending.pop(req_id, None)
                raise

        timeout = float(timeout_sec or self.config.timeout_sec)
        try:
            resp = waiter.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(
                f"MCP server '{self.config.name}' quá thời gian chờ ({timeout:.0f}s) ở lệnh '{method}'."
            ) from exc
        finally:
            with self._lock:
                self._pending.pop(req_id, None)

        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise RuntimeError(f"Lỗi MCP [{self.config.name}/{method}]: {msg}")
        return resp.get("result") or {}

    def list_tools(self) -> list[dict[str, Any]]:
        if not self.is_running() or not self._initialized:
            self.start()
        result = self._rpc_request("tools/list", {}, timeout_sec=self.config.timeout_sec)
        tools = result.get("tools") or []
        return [t for t in tools if isinstance(t, dict) and t.get("name")]

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        timeout_sec: int | None = None,
    ) -> str:
        if not self.is_running() or not self._initialized:
            self.start()
        result = self._rpc_request(
            "tools/call",
            {"name": tool_name, "arguments": arguments or {}},
            timeout_sec=timeout_sec or self.config.timeout_sec,
        )
        return self._format_tool_result(result)

    @staticmethod
    def _format_tool_result(result: dict[str, Any]) -> str:
        is_error = bool(result.get("isError", False))
        blocks = result.get("content")
        parts: list[str] = []
        if isinstance(blocks, list):
            for item in blocks:
                if not isinstance(item, dict):
                    parts.append(str(item))
                    continue
                btype = str(item.get("type") or "text").lower()
                if btype == "text":
                    parts.append(str(item.get("text") or ""))
                elif btype == "resource":
                    res = item.get("resource") or {}
                    uri = res.get("uri", "")
                    text = res.get("text", "")
                    parts.append(f"[Resource {uri}]\n{text}".strip())
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
        elif isinstance(result, dict) and result:
            parts.append(json.dumps(result, ensure_ascii=False))

        text = "\n".join(p for p in parts if p).strip()
        if is_error:
            return f"Lỗi từ công cụ MCP: {text or 'Không rõ nguyên nhân'}"
        return text or "(Công cụ MCP hoàn tất nhưng không trả về nội dung văn bản)"

    def _close_unlocked(self) -> None:
        self._initialized = False
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()


class MCPBridge:
    """Cầu nối Plugin MCP chuẩn (stdio JSON-RPC 2.0) có kiểm duyệt Guardrails toàn diện.

    Cho phép cắm thêm các MCP server cục bộ (SQLite, Git, Obsidian, Lịch...) qua `config/mcp_servers.json`
    mà không cần chỉnh sửa `core/tools.py`.
    """

    def __init__(
        self,
        guardrails: PermissionGuardrails,
        config_path: Path | None = None,
        auto_load: bool = True,
    ) -> None:
        self.guardrails = guardrails
        self.config_path = (config_path or DEFAULT_MCP_CONFIG_PATH).resolve()
        self.max_tools_per_agent: int = 4
        self.default_timeout_sec: int = 30
        self._configs: dict[str, MCPServerConfig] = {}
        self._clients: dict[str, MCPStdioClient] = {}
        self._tools: dict[str, MCPToolSpec] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()
        if auto_load:
            self.reload()

    def load_config(self) -> dict[str, MCPServerConfig]:
        if not self.config_path.exists():
            return {}
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.max_tools_per_agent = max(1, int(raw.get("max_tools_per_agent", 4)))
        self.default_timeout_sec = max(5, int(raw.get("default_timeout_sec", 30)))

        parsed: dict[str, MCPServerConfig] = {}
        servers_raw = raw.get("servers") or {}
        if not isinstance(servers_raw, dict):
            return parsed

        for name, item in servers_raw.items():
            if not isinstance(item, dict):
                continue
            cmd = str(item.get("command") or "").strip()
            if not cmd:
                continue
            args = tuple(str(a) for a in (item.get("args") or []))
            env_raw = item.get("env") or {}
            env = {str(k): str(v) for k, v in env_raw.items()} if isinstance(env_raw, dict) else {}
            overrides_raw = item.get("tool_risk_overrides") or {}
            overrides = {
                str(k): _parse_risk_level(v)
                for k, v in overrides_raw.items()
            } if isinstance(overrides_raw, dict) else {}
            allowed = tuple(
                str(a).strip().lower()
                for a in (item.get("allowed_agents") or ["dev", "research"])
                if str(a).strip()
            )
            parsed[str(name)] = MCPServerConfig(
                name=str(name),
                command=cmd,
                args=args,
                env=env,
                enabled=bool(item.get("enabled", False)),
                description=str(item.get("description") or ""),
                risk_level=_parse_risk_level(item.get("risk_level"), default=RiskLevel.YELLOW),
                tool_risk_overrides=overrides,
                allowed_agents=allowed or ("dev", "research"),
                timeout_sec=max(5, int(item.get("timeout_sec", self.default_timeout_sec))),
            )
        return parsed

    def _resolve_tool_risk(self, cfg: MCPServerConfig, tool_name: str) -> RiskLevel:
        if tool_name in cfg.tool_risk_overrides:
            return cfg.tool_risk_overrides[tool_name]
        if cfg.risk_level == RiskLevel.RED:
            return RiskLevel.RED
        if _MUTATING_TOOL_HINT_RE.search(tool_name):
            return RiskLevel.YELLOW
        return cfg.risk_level

    def reload(self) -> dict[str, Any]:
        """Đọc lại config/mcp_servers.json, khởi chạy các server đang bật và nạp danh sách tool."""
        with self._lock:
            self._close_all_unlocked()
            self._errors.clear()
            self._tools.clear()
            try:
                self._configs = self.load_config()
            except Exception as exc:
                self._configs = {}
                self._errors["_config"] = str(exc)
                return self.get_status_unlocked()

            for name, cfg in self._configs.items():
                if not cfg.enabled:
                    continue
                client = MCPStdioClient(cfg, self.guardrails)
                try:
                    raw_tools = client.list_tools()
                    self._clients[name] = client
                    for raw_t in raw_tools:
                        remote_name = str(raw_t.get("name") or "").strip()
                        if not remote_name:
                            continue
                        exposed = f"mcp__{_sanitize_ident(name)}__{_sanitize_ident(remote_name)}"
                        desc = str(raw_t.get("description") or f"Công cụ MCP {remote_name} từ server {name}").strip()
                        schema = raw_t.get("inputSchema") or {"type": "object", "properties": {}}
                        if not isinstance(schema, dict) or schema.get("type") != "object":
                            schema = {"type": "object", "properties": {}}
                        risk = self._resolve_tool_risk(cfg, remote_name)
                        self._tools[exposed] = MCPToolSpec(
                            server_name=name,
                            remote_name=remote_name,
                            exposed_name=exposed,
                            description=f"[MCP:{name} | {risk.value}] {desc}",
                            input_schema=schema,
                            risk_level=risk,
                            allowed_agents=cfg.allowed_agents,
                        )
                except Exception as exc:
                    client.close()
                    self._errors[name] = str(exc)

            return self.get_status_unlocked()

    def invoke_tool(self, exposed_name: str, arguments: dict[str, Any] | None = None) -> str:
        """Gọi 1 công cụ MCP bất kỳ — BẮT BUỘC đi qua cổng kiểm duyệt Guardrails trước khi thực thi."""
        spec = self._tools.get(exposed_name)
        if spec is None:
            raise ValueError(f"Không tìm thấy công cụ MCP: {exposed_name}")
        client = self._clients.get(spec.server_name)
        if client is None:
            raise RuntimeError(f"MCP server '{spec.server_name}' hiện không kết nối.")

        args_dict = dict(arguments or {})
        self.guardrails.validate_mcp_tool_call(
            server_name=spec.server_name,
            tool_name=spec.remote_name,
            arguments=args_dict,
            risk_level=spec.risk_level,
        )

        raw_out = client.call_tool(spec.remote_name, args_dict)
        if len(raw_out) > DEFAULT_MCP_MAX_OUTPUT_CHARS:
            raw_out = (
                raw_out[:DEFAULT_MCP_MAX_OUTPUT_CHARS]
                + f"\n... [Đã cắt gọn đầu ra MCP dài {len(raw_out)} ký tự để bảo vệ ngữ cảnh]"
            )
        return raw_out

    def get_tools_for_role(
        self,
        role_id: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Callable[..., Any]]]:
        """Trả về danh sách (schemas, handlers) các tool MCP được phân quyền cho Agent `role_id`."""
        canonical = role_id.strip().lower()
        schemas: list[dict[str, Any]] = []
        handlers: dict[str, Callable[..., Any]] = {}

        for exposed, spec in self._tools.items():
            if canonical not in spec.allowed_agents and "*" not in spec.allowed_agents:
                continue
            if len(schemas) >= self.max_tools_per_agent:
                break
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.exposed_name,
                        "description": spec.description,
                        "parameters": spec.input_schema,
                    },
                }
            )
            handlers[spec.exposed_name] = self._make_handler(spec.exposed_name)
        return schemas, handlers

    def _make_handler(self, exposed_name: str) -> Callable[..., str]:
        def _handler(**kwargs: Any) -> str:
            return self.invoke_tool(exposed_name, kwargs)

        return _handler

    def get_status_unlocked(self) -> dict[str, Any]:
        servers: list[dict[str, Any]] = []
        for name, cfg in self._configs.items():
            srv_tools = [
                {
                    "name": t.exposed_name,
                    "remote_name": t.remote_name,
                    "risk_level": t.risk_level.value,
                    "allowed_agents": list(t.allowed_agents),
                }
                for t in self._tools.values()
                if t.server_name == name
            ]
            servers.append(
                {
                    "name": name,
                    "enabled": cfg.enabled,
                    "connected": name in self._clients and self._clients[name].is_running(),
                    "description": cfg.description,
                    "risk_level": cfg.risk_level.value,
                    "allowed_agents": list(cfg.allowed_agents),
                    "tool_count": len(srv_tools),
                    "tools": srv_tools,
                    "error": self._errors.get(name),
                }
            )
        return {
            "config_path": str(self.config_path),
            "server_count": len(servers),
            "active_servers": sum(1 for s in servers if s["connected"]),
            "total_tools": len(self._tools),
            "config_error": self._errors.get("_config"),
            "servers": servers,
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self.get_status_unlocked()

    def _close_all_unlocked(self) -> None:
        for client in self._clients.values():
            try:
                client.close()
            except Exception:
                pass
        self._clients.clear()

    def close_all(self) -> None:
        with self._lock:
            self._close_all_unlocked()
