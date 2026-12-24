from __future__ import annotations

import atexit
import ctypes
from ctypes import wintypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

from config.settings import PROJECT_ROOT, get_ollama_base_url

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
    """Quản lý vòng đời tiến trình ngầm trên Windows:
    Khi người dùng bấm [X] tắt cửa sổ CMD / Terminal (hoặc nhấn Ctrl+C):
    1. Kernel Windows tự động diệt toàn bộ tiến trình con trong Job Object
       (`ollama.exe`, `llama-server.exe`) nhờ cờ `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
       — giải phóng sạch 100% VRAM ngay lập tức, không để sót tiến trình mồ côi.
    2. Bắt thêm `SetConsoleCtrlHandler` (`CTRL_CLOSE_EVENT`) và `atexit` để dọn sạch
       kể cả tiến trình Ollama đã chạy sẵn từ trước ngoài Job.
    """

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = (project_root or PROJECT_ROOT).resolve()
        self._job_handle: int | None = None
        self._ollama_proc: subprocess.Popen[bytes] | None = None
        self._ctrl_handler_ref = None  # Giữ tham chiếu tránh GC thu hồi callback ctypes
        self._shutdown_lock = threading.Lock()
        self._cleaned = False

    def setup(self) -> None:
        if sys.platform == "win32":
            self._create_kill_on_close_job()
            self._register_console_close_handler()
        atexit.register(self.shutdown_all)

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
        """Đảm bảo Ollama chạy với cấu hình 16GB VRAM ở ổ D VÀ gắn chặt vào cửa sổ CMD hiện tại."""
        base_url = get_ollama_base_url()
        if self._is_ollama_ready(base_url):
            # Gắn cả các tiến trình ollama đang chạy sẵn vào Job để tắt CMD là tắt sạch
            self._attach_existing_ollama_processes()
            return

        ollama_exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        exe_str = str(ollama_exe) if ollama_exe.exists() else "ollama"

        logs_dir = self.project_root / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        out_f = (logs_dir / "ollama_stdout.log").open("ab")
        err_f = (logs_dir / "ollama_stderr.log").open("ab")

        env = dict(os.environ)
        env.update(
            {
                "OLLAMA_FLASH_ATTENTION": "1",
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
                "OLLAMA_NUM_PARALLEL": "1",
                "OLLAMA_MAX_LOADED_MODELS": "1",
                "OLLAMA_KEEP_ALIVE": "-1",
                "OLLAMA_MODELS": str(self.project_root / "models"),
            }
        )

        creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._ollama_proc = subprocess.Popen(
            [exe_str, "serve"],
            cwd=str(self.project_root),
            env=env,
            stdout=out_f,
            stderr=err_f,
            creationflags=creation_flags,
        )
        self.attach_pid_to_job(self._ollama_proc.pid)

        for _ in range(40):
            if self._is_ollama_ready(base_url):
                return
            time.sleep(0.5)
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
    def _is_ollama_ready(base_url: str) -> bool:
        try:
            r = requests.get(f"{base_url}/api/tags", timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    def shutdown_all(self) -> None:
        """Dừng triệt để toàn bộ tiến trình ngầm (Ollama + llama-server) để trả lại 100% VRAM."""
        with self._shutdown_lock:
            if self._cleaned:
                return
            self._cleaned = True

        if self._ollama_proc and self._ollama_proc.poll() is None:
            try:
                self._ollama_proc.terminate()
            except Exception:
                pass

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
