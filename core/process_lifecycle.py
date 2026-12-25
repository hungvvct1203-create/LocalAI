from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import BinaryIO

import requests

from config.settings import PROJECT_ROOT, get_ollama_base_url

if sys.platform == "win32":
    from ctypes import wintypes

    # Hằng số Win32 API cho Job Object & Console Control Handler
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JobObjectExtendedLimitInformation = 9
    PROCESS_TERMINATE = 0x0001
    PROCESS_SET_QUOTA = 0x0100

    CTRL_C_EVENT = 0
    CTRL_BREAK_EVENT = 1
    CTRL_CLOSE_EVENT = 2
    CTRL_LOGOFF_EVENT = 5
    CTRL_SHUTDOWN_EVENT = 6

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


class ScopedProcessGuard:
    """Quản lý vòng đời tiến trình ngầm đa nền tảng (Windows & Linux):
    - Windows: Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) + `SetConsoleCtrlHandler`
      tự diệt toàn bộ `ollama.exe` / `llama-server.exe` khi đóng CMD hoặc nhấn Ctrl+C.
    - Linux/POSIX: Bắt tín hiệu `SIGTERM` / `SIGHUP` + `atexit` để dừng tiến trình con
      Ollama do LocalAI tự khởi chạy (không động vào `ollama.service` hệ thống) và
      đóng sạch toàn bộ file handle log.
    """

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = (project_root or PROJECT_ROOT).resolve()
        self._job_handle: int | None = None
        self._ollama_proc: subprocess.Popen[bytes] | None = None
        self._stdout_log: BinaryIO | None = None
        self._stderr_log: BinaryIO | None = None
        self._ctrl_handler_ref = None  # Giữ tham chiếu tránh GC thu hồi callback ctypes
        self._prev_signal_handlers: dict[int, object] = {}
        self._shutdown_lock = threading.Lock()
        self._cleaned = False

    def setup(self) -> None:
        if sys.platform == "win32":
            self._create_kill_on_close_job()
            self._register_console_close_handler()
        else:
            self._register_posix_signal_handlers()
        atexit.register(self.shutdown_all)

    def _register_posix_signal_handlers(self) -> None:
        """Bắt SIGTERM/SIGHUP trên Linux để dọn tiến trình con và đóng file handle log sạch sẽ."""
        if threading.current_thread() is not threading.main_thread():
            return
        for sig_name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                prev_handler = signal.getsignal(sig)
                self._prev_signal_handlers[sig] = prev_handler

                def _make_handler(s: int, prev: object):
                    def _handle_signal(signum: int, frame: object) -> None:
                        self.shutdown_all()
                        if callable(prev):
                            prev(signum, frame)
                        else:
                            raise SystemExit(128 + s)

                    return _handle_signal

                signal.signal(sig, _make_handler(sig, prev_handler))
            except (OSError, ValueError):
                continue

    def _close_log_handles(self) -> None:
        for attr in ("_stdout_log", "_stderr_log"):
            handle = getattr(self, attr, None)
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def _create_kill_on_close_job(self) -> None:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            return

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            wintypes.HANDLE(h_job),
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if ok:
            self._job_handle = h_job

    def attach_pid_to_job(self, pid: int) -> bool:
        if sys.platform != "win32" or not self._job_handle:
            return False
        kernel32 = ctypes.windll.kernel32
        h_proc = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
        if not h_proc:
            return False
        try:
            return bool(
                kernel32.AssignProcessToJobObject(
                    wintypes.HANDLE(self._job_handle),
                    wintypes.HANDLE(h_proc),
                )
            )
        finally:
            kernel32.CloseHandle(wintypes.HANDLE(h_proc))

    def _register_console_close_handler(self) -> None:
        HANDLER_ROUTINE = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def _on_ctrl_event(ctrl_type: int) -> bool:
            if ctrl_type in (
                CTRL_CLOSE_EVENT,
                CTRL_C_EVENT,
                CTRL_BREAK_EVENT,
                CTRL_LOGOFF_EVENT,
                CTRL_SHUTDOWN_EVENT,
            ):
                self.shutdown_all()
            return False  # Cho phép xử lý đóng cửa sổ tiếp tục bình thường

        self._ctrl_handler_ref = HANDLER_ROUTINE(_on_ctrl_event)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(self._ctrl_handler_ref, True)

    def ensure_ollama_bound(self) -> None:
        """Đảm bảo Ollama chạy với cấu hình 16GB VRAM tối ưu và gắn vòng đời vào phiên hiện tại."""
        base_url = get_ollama_base_url()
        ready, detail = self._probe_ollama(base_url)
        if ready:
            # Trên Windows: gắn cả các tiến trình ollama đang chạy sẵn vào Job để tắt CMD là tắt sạch
            self._attach_existing_ollama_processes()
            return
        if detail:
            raise RuntimeError(
                f"Ollama đang chạy tại {base_url} nhưng trả lỗi: {detail}. "
                "Hãy kiểm tra OLLAMA_MODELS trong /etc/systemd/system/ollama.service.d/override.conf "
                "và quyền truy cập thư mục model rồi chạy `sudo systemctl daemon-reload && sudo systemctl restart ollama`."
            )

        if sys.platform == "win32":
            ollama_exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
            exe_str = str(ollama_exe) if ollama_exe.exists() else (shutil.which("ollama") or "ollama")
        else:
            exe_str = shutil.which("ollama") or "/usr/local/bin/ollama"

        logs_dir = self.project_root / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        self._close_log_handles()
        self._stdout_log = (logs_dir / "ollama_stdout.log").open("ab")
        self._stderr_log = (logs_dir / "ollama_stderr.log").open("ab")

        env = dict(os.environ)
        env.update(
            {
                "OLLAMA_FLASH_ATTENTION": env.get("OLLAMA_FLASH_ATTENTION", "1"),
                "OLLAMA_KV_CACHE_TYPE": env.get("OLLAMA_KV_CACHE_TYPE", "q8_0"),
                "OLLAMA_NUM_PARALLEL": env.get("OLLAMA_NUM_PARALLEL", "1"),
                "OLLAMA_MAX_LOADED_MODELS": env.get("OLLAMA_MAX_LOADED_MODELS", "1"),
                "OLLAMA_KEEP_ALIVE": env.get("OLLAMA_KEEP_ALIVE", "-1"),
                "OLLAMA_MODELS": env.get("OLLAMA_MODELS", str(self.project_root / "models")),
            }
        )

        creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._ollama_proc = subprocess.Popen(
                [exe_str, "serve"],
                cwd=str(self.project_root),
                env=env,
                stdout=self._stdout_log,
                stderr=self._stderr_log,
                creationflags=creation_flags,
                start_new_session=(sys.platform != "win32"),
            )
        except Exception:
            self._close_log_handles()
            raise
        self.attach_pid_to_job(self._ollama_proc.pid)

        for _ in range(40):
            if self._ollama_proc.poll() is not None:
                self._close_log_handles()
                raise RuntimeError(
                    f"Tiến trình Ollama thoát sớm (code={self._ollama_proc.returncode}). "
                    f"Xem log tại {logs_dir / 'ollama_stderr.log'}."
                )
            if self._is_ollama_ready(base_url):
                return
            time.sleep(0.5)
        self._close_log_handles()
        raise RuntimeError(f"Không khởi động được Ollama tại {base_url}")

    def _attach_existing_ollama_processes(self) -> None:
        if sys.platform != "win32":
            return
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-Process ollama,llama-server -ErrorAction SilentlyContinue).Id"],
            capture_output=True,
            text=True,
        )
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.isdigit():
                self.attach_pid_to_job(int(line))

    @staticmethod
    def _probe_ollama(base_url: str) -> tuple[bool, str | None]:
        """Trả về (ready, error_detail). error_detail != None khi Ollama đang lắng nghe nhưng trả lỗi HTTP."""
        try:
            r = requests.get(f"{base_url}/api/tags", timeout=1.5)
            if r.status_code == 200:
                return True, None
            return False, f"HTTP {r.status_code}: {r.text.strip()[:300]}"
        except Exception:
            return False, None

    @classmethod
    def _is_ollama_ready(cls, base_url: str) -> bool:
        ready, _ = cls._probe_ollama(base_url)
        return ready

    def shutdown_all(self) -> None:
        """Dừng triệt để tiến trình ngầm do phiên này khởi chạy và đóng sạch file handle log."""
        with self._shutdown_lock:
            if self._cleaned:
                return
            self._cleaned = True

        if self._ollama_proc and self._ollama_proc.poll() is None:
            try:
                if sys.platform != "win32":
                    os.killpg(os.getpgid(self._ollama_proc.pid), signal.SIGTERM)
                else:
                    self._ollama_proc.terminate()
                self._ollama_proc.wait(timeout=3.0)
            except Exception:
                try:
                    if sys.platform != "win32":
                        os.killpg(os.getpgid(self._ollama_proc.pid), signal.SIGKILL)
                    else:
                        self._ollama_proc.kill()
                except Exception:
                    pass

        self._close_log_handles()

        if sys.platform == "win32":
            for img in ("ollama.exe", "llama-server.exe"):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/IM", img],
                    capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            if self._job_handle:
                ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(self._job_handle))
                self._job_handle = None
