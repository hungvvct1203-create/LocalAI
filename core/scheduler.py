from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from core.conversations import ConversationStore
from core.guardrails import PermissionGuardrails, UserCancelledError
from core.llm_client import OllamaClient

DEFAULT_SCHEDULES_FILENAME = "schedules.json"


def _deny_yellow_approval(_prompt: str) -> bool:
    """Khóa cứng Mức Xanh cho tác vụ định kỳ: luôn từ chối mọi lệnh Mức Vàng để không bao giờ treo chờ duyệt hay thay đổi hệ thống."""
    return False


def make_green_only_guardrails(project_root: Path) -> PermissionGuardrails:
    """Tạo thể hiện Guardrails khóa cứng Mức Xanh dành riêng cho Trình lập lịch chạy nền."""
    return PermissionGuardrails(
        project_root=project_root,
        approval_callback=_deny_yellow_approval,
    )


def _match_cron_field(expr: str, value: int, min_val: int, max_val: int) -> bool:
    token = (expr or "*").strip()
    if token == "*":
        return True
    for part in token.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if "/" in part:
            base, step_str = part.split("/", 1)
            try:
                step = max(1, int(step_str))
            except ValueError:
                return False
        else:
            base = part

        if base == "*":
            if (value - min_val) % step == 0:
                return True
            continue

        if "-" in base:
            lo_s, hi_s = base.split("-", 1)
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError:
                return False
            if lo <= value <= hi and (value - lo) % step == 0:
                return True
            continue

        try:
            exact = int(base)
        except ValueError:
            return False
        if exact == value:
            return True
    return False


def matches_cron_expression(cron_expr: str, dt: datetime.datetime) -> bool:
    """Kiểm tra thời điểm `dt` có khớp biểu thức cron 5 trường (`phút giờ ngày tháng thứ`) không."""
    fields = (cron_expr or "").strip().split()
    if len(fields) != 5:
        return False
    minute_f, hour_f, dom_f, month_f, dow_f = fields
    # Python weekday(): Mon=0..Sun=6 -> chuẩn cron Sun=0 (hoặc 7), Mon=1..Sat=6
    cron_dow = (dt.weekday() + 1) % 7
    dow_match = _match_cron_field(dow_f, cron_dow, 0, 7) or (
        cron_dow == 0 and _match_cron_field(dow_f, 7, 0, 7)
    )
    return (
        _match_cron_field(minute_f, dt.minute, 0, 59)
        and _match_cron_field(hour_f, dt.hour, 0, 23)
        and _match_cron_field(dom_f, dt.day, 1, 31)
        and _match_cron_field(month_f, dt.month, 1, 12)
        and dow_match
    )


@dataclass
class ScheduledJob:
    id: str
    name: str
    task_type: str = "prompt"  # "prompt" | "disk_check"
    prompt: str = ""
    enabled: bool = False
    interval_minutes: int | None = None
    daily_at: str | None = None  # "HH:MM"
    cron: str | None = None      # "MIN HOUR DOM MON DOW"
    conversation_id: str | None = None
    last_run_at: str | None = None
    last_status: str = "never"
    last_error: str | None = None
    run_count: int = 0
    risk_level: str = "GREEN"    # Khóa cứng Mức Xanh

    def is_due(self, now: datetime.datetime) -> bool:
        if not self.enabled:
            return False
        last_dt: datetime.datetime | None = None
        if self.last_run_at:
            try:
                last_dt = datetime.datetime.fromisoformat(self.last_run_at)
            except ValueError:
                last_dt = None

        if self.interval_minutes is not None and self.interval_minutes > 0:
            if last_dt is None:
                return True
            elapsed_min = (now - last_dt).total_seconds() / 60.0
            return elapsed_min >= float(self.interval_minutes)

        if self.daily_at:
            try:
                hh_s, mm_s = self.daily_at.strip().split(":", 1)
                hh, mm = int(hh_s), int(mm_s)
            except ValueError:
                return False
            if now.hour == hh and now.minute == mm:
                if last_dt is not None and last_dt.date() == now.date() and last_dt.hour == hh and last_dt.minute == mm:
                    return False
                return True
            return False

        if self.cron:
            if matches_cron_expression(self.cron, now):
                if (
                    last_dt is not None
                    and last_dt.year == now.year
                    and last_dt.month == now.month
                    and last_dt.day == now.day
                    and last_dt.hour == now.hour
                    and last_dt.minute == now.minute
                ):
                    return False
                return True
            return False

        return False


def _default_sample_jobs() -> list[ScheduledJob]:
    return [
        ScheduledJob(
            id="sched_disk_daily",
            name="Kiểm tra dung lượng đĩa & GPU buổi sáng",
            task_type="disk_check",
            prompt="Kiểm tra dung lượng ổ cứng, RAM và VRAM GPU hiện tại.",
            enabled=False,
            daily_at="08:00",
        ),
        ScheduledJob(
            id="sched_tech_news",
            name="Tổng hợp tin công nghệ buổi sáng",
            task_type="prompt",
            prompt=(
                "Tra cứu nhanh 3 tin nổi bật mới nhất về AI mã nguồn mở hoặc Python hôm nay, "
                "tóm tắt ngắn gọn kèm nguồn gốc (chỉ đọc, không chạy lệnh hệ thống)."
            ),
            enabled=False,
            daily_at="08:30",
        ),
    ]


def build_disk_health_report(project_root: Path) -> str:
    """Báo cáo sức khỏe ổ đĩa, RAM, GPU (chỉ đọc, 0 VRAM, Mức Xanh tuyệt đối)."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"### 📊 Báo cáo định kỳ hệ thống ({now_str})", ""]

    # 1. Ổ đĩa chứa LocalAI và ổ gốc /
    seen_devs: set[int] = set()
    for label, target in (("Thư mục LocalAI", project_root), ("Phân vùng gốc /", Path("/"))):
        try:
            st = os.stat(target)
            if st.st_dev in seen_devs:
                continue
            seen_devs.add(st.st_dev)
            usage = shutil.disk_usage(target)
            total_gb = usage.total / (1024 ** 3)
            used_gb = usage.used / (1024 ** 3)
            free_gb = usage.free / (1024 ** 3)
            pct = (usage.used / usage.total * 100.0) if usage.total else 0.0
            warn = " ⚠️ Sắp đầy!" if pct >= 85.0 else ""
            lines.append(
                f"- **{label}** (`{target}`): Đã dùng **{used_gb:.1f} / {total_gb:.1f} GiB** "
                f"({pct:.1f}%), còn trống **{free_gb:.1f} GiB**{warn}"
            )
        except OSError as exc:
            lines.append(f"- **{label}**: Không đọc được ({exc})")

    # 2. RAM trên Linux (/proc/meminfo)
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            vals: dict[str, int] = {}
            for ln in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" in ln:
                    k, rest = ln.split(":", 1)
                    parts = rest.strip().split()
                    if parts and parts[0].isdigit():
                        vals[k.strip()] = int(parts[0])
            total_kb = vals.get("MemTotal", 0)
            avail_kb = vals.get("MemAvailable", 0)
            if total_kb > 0:
                used_gb = (total_kb - avail_kb) / (1024 ** 2)
                total_gb = total_kb / (1024 ** 2)
                pct = (total_kb - avail_kb) / total_kb * 100.0
                lines.append(f"- **RAM hệ thống**: Đã dùng **{used_gb:.1f} / {total_gb:.1f} GiB** ({pct:.1f}%)")
        except OSError:
            pass

    # 3. GPU VRAM (nếu có nvidia-smi)
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpu_line = proc.stdout.strip().splitlines()[0]
            lines.append(f"- **GPU**: `{gpu_line}`")
    except Exception:
        pass

    # 4. Thống kê nhanh workspace/sandbox
    sandbox = project_root / "workspace" / "sandbox"
    if sandbox.exists():
        files = [p for p in sandbox.rglob("*") if p.is_file() and p.name != ".gitkeep"]
        total_mb = sum(p.stat().st_size for p in files) / (1024 ** 2)
        lines.append(f"- **Hộp cát `workspace/sandbox/`**: {len(files)} tệp ({total_mb:.2f} MiB)")

    return "\n".join(lines)


class BackgroundScheduler:
    """Trình lập lịch việc định kỳ an toàn cho LocalAI:
    - Bắt buộc xếp hàng qua `llm.enqueue_idle_task(...)` (chỉ chạy khi người dùng không chat -> không tranh GPU).
    - Khóa cứng ở Mức Xanh (`approval_callback = lambda _: False`, cấm mọi lệnh Mức Vàng / Đỏ).
    - Tự động lưu báo cáo vào hội thoại trong `ConversationStore` và đánh dấu chưa đọc để người dùng xem lại.
    """

    def __init__(
        self,
        project_root: Path,
        llm_client: OllamaClient,
        conversations: ConversationStore,
        schedules_path: Path | None = None,
        prompt_runner: Callable[[ScheduledJob, PermissionGuardrails], str] | None = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.llm = llm_client
        self.conversations = conversations
        self.schedules_path = (
            schedules_path or (self.project_root / "workspace" / DEFAULT_SCHEDULES_FILENAME)
        ).resolve()
        self._prompt_runner = prompt_runner
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._jobs: dict[str, ScheduledJob] = {}
        self._load()

    def _load(self) -> None:
        self.schedules_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.schedules_path.exists():
            self._jobs = {j.id: j for j in _default_sample_jobs()}
            self._save_unlocked()
            return
        try:
            raw = json.loads(self.schedules_path.read_text(encoding="utf-8"))
            items = raw.get("jobs") if isinstance(raw, dict) else raw
            loaded: dict[str, ScheduledJob] = {}
            for item in items or []:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                item_clean = dict(item)
                # Luôn ép Mức Xanh ngay cả khi người dùng sửa tay file JSON
                item_clean["risk_level"] = "GREEN"
                job = ScheduledJob(**{k: v for k, v in item_clean.items() if k in ScheduledJob.__dataclass_fields__})
                loaded[job.id] = job
            self._jobs = loaded
        except Exception:
            self._jobs = {j.id: j for j in _default_sample_jobs()}
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        payload = {
            "version": "1.0",
            "policy": "GREEN_ONLY_IDLE_QUEUE",
            "jobs": [asdict(j) for j in self._jobs.values()],
        }
        tmp = self.schedules_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.schedules_path)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(j) for j in self._jobs.values()]

    def add_job(
        self,
        name: str,
        task_type: str = "prompt",
        prompt: str = "",
        enabled: bool = True,
        interval_minutes: int | None = None,
        daily_at: str | None = None,
        cron: str | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Tên tác vụ định kỳ không được để trống.")
        ttype = (task_type or "prompt").strip().lower()
        if ttype not in {"prompt", "disk_check"}:
            raise ValueError(f"Loại tác vụ không hỗ trợ: {ttype} (chỉ hỗ trợ 'prompt' hoặc 'disk_check').")
        if ttype == "prompt" and not (prompt or "").strip():
            raise ValueError("Tác vụ loại 'prompt' cần có nội dung yêu cầu.")
        if interval_minutes is None and not daily_at and not cron:
            raise ValueError("Cần chỉ định ít nhất 1 lịch chạy: interval_minutes, daily_at hoặc cron.")

        jid = (job_id or f"sched_{uuid.uuid4().hex[:8]}").strip()
        job = ScheduledJob(
            id=jid,
            name=clean_name,
            task_type=ttype,
            prompt=(prompt or "").strip(),
            enabled=bool(enabled),
            interval_minutes=int(interval_minutes) if interval_minutes is not None else None,
            daily_at=(daily_at or "").strip() or None,
            cron=(cron or "").strip() or None,
            risk_level="GREEN",
        )
        with self._lock:
            self._jobs[jid] = job
            self._save_unlocked()
            return asdict(job)

    def remove_job(self, job_id: str) -> bool:
        with self._lock:
            removed = self._jobs.pop(job_id, None) is not None
            if removed:
                self._save_unlocked()
            return removed

    def toggle_job(self, job_id: str, enabled: bool | None = None) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.enabled = (not job.enabled) if enabled is None else bool(enabled)
            self._save_unlocked()
            return asdict(job)

    def _default_run_prompt_job(self, job: ScheduledJob, green_guardrails: PermissionGuardrails) -> str:
        from core.orchestrator import MultiAgentOrchestrator

        orch = MultiAgentOrchestrator(
            llm_client=self.llm,
            guardrails=green_guardrails,
            strict_brief=False,
            persist_history=False,
            enable_dense_rag=False,
        )
        return orch.handle_request(job.prompt)

    def _execute_job_worker(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job_snapshot = ScheduledJob(**asdict(job))

        # Luôn khóa cứng Guardrails ở Mức Xanh
        green_guardrails = make_green_only_guardrails(self.project_root)
        status = "ok"
        err_msg: str | None = None
        output = ""
        try:
            if job_snapshot.task_type == "disk_check":
                output = build_disk_health_report(self.project_root)
            else:
                runner = self._prompt_runner or self._default_run_prompt_job
                output = runner(job_snapshot, green_guardrails)
        except UserCancelledError as exc:
            status = "blocked_yellow"
            err_msg = str(exc)
            output = f"⚠️ Tác vụ định kỳ bị chặn do yêu cầu thao tác Mức Vàng (khóa cứng Mức Xanh): {exc}"
        except PermissionError as exc:
            status = "blocked_red"
            err_msg = str(exc)
            output = f"🛑 Tác vụ định kỳ bị chặn bởi Guardrails: {exc}"
        except Exception as exc:
            status = "error"
            err_msg = str(exc)
            output = f"❌ Lỗi khi chạy tác vụ định kỳ '{job_snapshot.name}': {exc}"

        # Lưu báo cáo vào ConversationStore để người dùng mở xem bất cứ lúc nào
        conv_id = job_snapshot.conversation_id
        conv = self.conversations.get_conversation(conv_id) if conv_id else None
        created_new = False
        if conv is None or conv.get("id") != conv_id:
            conv = self.conversations.create_conversation(title=f"[Định kỳ] {job_snapshot.name}"[:60])
            conv_id = conv["id"]
            created_new = True

        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        self.conversations.append_turn(
            conv_id=conv_id,
            user_msg=f"⏰ [Lịch tự động • {stamp}] {job_snapshot.name}",
            assistant_msg=output,
            route=f"scheduler:{job_snapshot.task_type}",
        )
        if created_new:
            self.conversations.rename(conv_id, f"[Định kỳ] {job_snapshot.name}"[:60])
        # Đánh dấu chưa đọc để nổi bật trong danh sách hội thoại
        updated_conv = self.conversations.get_conversation(conv_id)
        if updated_conv and not updated_conv.get("unread"):
            self.conversations.toggle_unread(conv_id)

        with self._lock:
            live = self._jobs.get(job_id)
            if live is not None:
                live.conversation_id = conv_id
                live.last_status = status
                live.last_error = err_msg
                live.run_count += 1
                self._save_unlocked()

    def _enqueue_job(self, job: ScheduledJob, now: datetime.datetime) -> None:
        job.last_run_at = now.isoformat(timespec="seconds")
        job.last_status = "queued"
        self._save_unlocked()
        # BẮT BUỘC đi qua Idle Queue của OllamaClient để không bao giờ tranh GPU với người dùng
        self.llm.enqueue_idle_task(
            f"scheduler:{job.id}",
            lambda jid=job.id: self._execute_job_worker(jid),
        )

    def run_job_now(self, job_id: str) -> bool:
        """Đưa ngay 1 tác vụ định kỳ vào Idle Queue (vẫn đợi phiên chat hiện tại xong mới chạy)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            self._enqueue_job(job, datetime.datetime.now())
            return True

    def tick(self, now: datetime.datetime | None = None) -> list[str]:
        """Kiểm tra toàn bộ lịch đến hạn tại thời điểm `now` và xếp vào Idle Queue."""
        current = now or datetime.datetime.now()
        enqueued: list[str] = []
        with self._lock:
            for job in self._jobs.values():
                if job.is_due(current):
                    self._enqueue_job(job, current)
                    enqueued.append(job.id)
        return enqueued

    def start(self, poll_interval_sec: float = 30.0) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()

            def _loop() -> None:
                while not self._stop_event.is_set():
                    try:
                        self.tick()
                    except Exception:
                        pass
                    self._stop_event.wait(timeout=max(1.0, float(poll_interval_sec)))

            self._thread = threading.Thread(target=_loop, name="localai-scheduler", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
