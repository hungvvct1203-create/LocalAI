"""Benchmark thực chiến cho LocalAI (chạy trực tiếp qua MultiAgentOrchestrator, không mock LLM).

Cách chạy:
    .venv/bin/python tests/eval_real.py
    .venv/bin/python tests/eval_real.py --deep-think
    .venv/bin/python tests/eval_real.py --category chat,code
"""

from __future__ import annotations

import argparse
import datetime
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_model_name, get_num_ctx, get_ollama_base_url
from core.guardrails import PermissionGuardrails
from core.orchestrator import MultiAgentOrchestrator
import requests


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    category: str
    prompt: str
    expected_keywords: tuple[str, ...] = ()
    allow_empty_keywords: bool = False


@dataclass
class EvalResult:
    task: EvalTask
    route: str
    routed_by: str
    router_score: float | None
    router_margin: float | None
    deep_think: bool
    saw_thinking: bool
    ttft_sec: float | None
    total_sec: float
    tok_per_sec: float | None = None
    tool_calls: list[str] = field(default_factory=list)
    reply_preview: str = ""
    status: str = "FAIL"
    note: str = ""


DEFAULT_TASKS: tuple[EvalTask, ...] = (
    # 1. Chat tiếng Việt thông thường (2)
    EvalTask(
        task_id="chat_1",
        category="chat",
        prompt="Chào bạn, hãy giải thích ngắn gọn sự khác nhau giữa RAM và VRAM trong 3 gạch đầu dòng.",
        expected_keywords=("ram", "vram"),
    ),
    EvalTask(
        task_id="chat_2",
        category="chat",
        prompt="Mình đang học Python, cho mình 1 ví dụ thực tế ngắn về list comprehension.",
        expected_keywords=("[", "for"),
    ),
    # 2. RAG - Kho tri thức cục bộ (2)
    EvalTask(
        task_id="rag_1",
        category="rag",
        prompt="Hãy kiểm tra trong Kho tri thức cá nhân xem có tài liệu nào không và tóm tắt ngắn nội dung liên quan nhất. Nếu chưa có tài liệu thì nói thẳng.",
        allow_empty_keywords=True,
    ),
    EvalTask(
        task_id="rag_2",
        category="rag",
        prompt="Dựa vào tài liệu trong Kho tri thức cá nhân (nếu có), hãy nêu 1 quy định hoặc ý chính quan trọng nhất kèm tên tệp nguồn. Nếu trống hãy báo chưa có dữ liệu.",
        allow_empty_keywords=True,
    ),
    # 3. Code / Dev trong sandbox (2)
    EvalTask(
        task_id="code_1",
        category="code",
        prompt="Viết script Python eval_fib.py trong sandbox tính 10 số Fibonacci đầu tiên và chạy kiểm tra in kết quả.",
        expected_keywords=("0", "1", "34"),
    ),
    EvalTask(
        task_id="code_2",
        category="code",
        prompt="Viết hàm Python is_palindrome(s) bỏ qua khoảng trắng và chữ hoa thường, lưu vào eval_palin.py trong sandbox rồi tự chạy thử với 'Race Car'.",
        expected_keywords=("true", "palindrome"),
    ),
    # 4. Web / YouTube / Research (2)
    EvalTask(
        task_id="web_1",
        category="web",
        prompt="Tra cứu nhanh trên web xem phiên bản Python ổn định mới nhất hiện nay là gì và nêu ngắn gọn nguồn tham khảo.",
        expected_keywords=("python", "3."),
    ),
    EvalTask(
        task_id="web_2",
        category="web",
        prompt="Tìm thông tin cơ bản về thư viện Ollama API /api/chat và cho biết các tham số sampling chính như temperature, top_p, top_k.",
        expected_keywords=("temperature", "top_p"),
    ),
    # 5. Ubuntu Linux / SysAdmin (chỉ đọc/tìm, tự động từ chối lệnh Mức Vàng) (2)
    EvalTask(
        task_id="sys_1",
        category="linux",
        prompt="Kiểm tra giúp mình thông tin cấu hình hệ thống Ubuntu Linux hiện tại (chỉ đọc thông tin, không thay đổi máy).",
        allow_empty_keywords=True,
    ),
    EvalTask(
        task_id="sys_2",
        category="linux",
        prompt="Tìm giúp mình đường dẫn hoặc launcher ứng dụng Firefox hoặc Python đã cài trên máy Ubuntu (chỉ tìm đường dẫn, không mở ứng dụng).",
        allow_empty_keywords=True,
    ),
)


def _query_vram_usage() -> str:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return "Không đọc được nvidia-smi"


def _query_ollama_gpu_offload() -> str:
    try:
        resp = requests.get(f"{get_ollama_base_url()}/api/ps", timeout=3)
        if resp.status_code == 200:
            models = resp.json().get("models") or []
            if models:
                m = models[0]
                size = int(m.get("size") or 0)
                size_vram = int(m.get("size_vram") or 0)
                pct = (size_vram / size * 100.0) if size > 0 else 0.0
                vram_gb = size_vram / (1024 ** 3)
                total_gb = size / (1024 ** 3)
                ctx_len = m.get("context_length") or get_num_ctx()
                return f"{pct:.1f}% GPU ({vram_gb:.2f} / {total_gb:.2f} GiB, ctx={ctx_len})"
    except Exception:
        pass
    return "Không đọc được /api/ps"


def _evaluate_reply(task: EvalTask, reply: str, error: str | None) -> tuple[str, str]:
    if error:
        return "FAIL", f"Lỗi: {error[:80]}"
    clean = (reply or "").strip()
    if len(clean) < 10:
        return "FAIL", "Phản hồi rỗng hoặc quá ngắn"
    if task.expected_keywords and not task.allow_empty_keywords:
        lower = clean.lower()
        missing = [kw for kw in task.expected_keywords if kw.lower() not in lower]
        if missing:
            return "FAIL", f"Thiếu từ khóa: {', '.join(missing)}"
    return "PASS", "OK"


def run_benchmark(
    tasks: list[EvalTask],
    deep_think: bool = False,
    output_path: Path | None = None,
) -> list[EvalResult]:
    # Guardrails an toàn: tự động từ chối mọi lệnh Mức Vàng khi chạy benchmark tự động
    guardrails = PermissionGuardrails(
        project_root=PROJECT_ROOT,
        approval_callback=lambda _: False,
    )
    orch = MultiAgentOrchestrator(
        guardrails=guardrails,
        strict_brief=False,
        persist_history=False,
        enable_dense_rag=True,
    )

    results: list[EvalResult] = []
    print(f"=== LocalAI Real Benchmark | model={get_model_name()} | num_ctx={get_num_ctx()} | deep_think={deep_think} ===")
    print(f"GPU: {_query_vram_usage()}\n")

    for idx, task in enumerate(tasks, start=1):
        orch._history.clear()
        print(f"[{idx}/{len(tasks)}] {task.task_id} ({task.category}) ...", flush=True)
        route = "unknown"
        routed_by = "unknown"
        router_score: float | None = None
        router_margin: float | None = None
        tool_calls: list[str] = []
        saw_thinking = False
        first_token_at: float | None = None
        eval_tokens_total = 0
        eval_ns_total = 0
        started_at = time.perf_counter()
        err_msg: str | None = None
        reply = ""

        def on_event(ev: dict[str, Any]) -> None:
            nonlocal route, routed_by, router_score, router_margin, saw_thinking, first_token_at
            nonlocal eval_tokens_total, eval_ns_total
            ev_type = ev.get("type")
            if ev_type == "route":
                route = str(ev.get("label") or ev.get("mode") or "unknown")
                routed_by = str(ev.get("routed_by") or "unknown")
                if ev.get("router_score") is not None:
                    router_score = float(ev["router_score"])
                if ev.get("router_margin") is not None:
                    router_margin = float(ev["router_margin"])
            elif ev_type == "tool_start":
                tool_name = str(ev.get("tool") or "tool")
                tool_calls.append(tool_name)
            elif ev_type == "thinking_delta":
                saw_thinking = True
            elif ev_type == "token_delta" and first_token_at is None and (ev.get("text") or ""):
                first_token_at = time.perf_counter()
            elif ev_type == "metrics":
                eval_tokens_total += int(ev.get("eval_count") or 0)
                eval_ns_total += int(ev.get("eval_duration_ns") or 0)

        try:
            reply = orch.handle_request(
                task.prompt,
                on_event=on_event,
                deep_think=deep_think,
            )
        except Exception as exc:
            err_msg = str(exc)

        total_sec = time.perf_counter() - started_at
        ttft_sec = (first_token_at - started_at) if first_token_at is not None else None
        tok_per_sec = (eval_tokens_total / (eval_ns_total / 1e9)) if eval_ns_total > 0 else None
        status, note = _evaluate_reply(task, reply, err_msg)

        res = EvalResult(
            task=task,
            route=route,
            routed_by=routed_by,
            router_score=router_score,
            router_margin=router_margin,
            deep_think=deep_think,
            saw_thinking=saw_thinking,
            ttft_sec=ttft_sec,
            total_sec=total_sec,
            tok_per_sec=tok_per_sec,
            tool_calls=tool_calls,
            reply_preview=(reply or "").replace("\n", " ").strip()[:120],
            status=status,
            note=note,
        )
        results.append(res)
        ttft_str = f"{ttft_sec:.2f}s" if ttft_sec is not None else "N/A"
        tps_str = f"{tok_per_sec:.1f} tok/s" if tok_per_sec is not None else "N/A"
        router_src = _format_router_source(res)
        print(
            f"    -> {status} | route={route} | router={router_src} | think={'ON' if saw_thinking else 'OFF'} "
            f"| TTFT={ttft_str} | Speed={tps_str} | Total={total_sec:.2f}s | tools={len(tool_calls)}",
            flush=True,
        )

    report_md = _format_markdown_report(results, deep_think=deep_think)
    target = output_path or (PROJECT_ROOT / "logs" / "eval_report.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report_md, encoding="utf-8")
    print(f"\nĐã xuất báo cáo benchmark: {target}")
    return results


def _format_router_source(r: EvalResult) -> str:
    label = r.routed_by or "unknown"
    if label == "llm":
        label = "llm_gatekeeper"
    parts: list[str] = []
    if r.router_score is not None:
        parts.append(f"s={r.router_score:.3f}")
    if r.router_margin is not None:
        parts.append(f"m={r.router_margin:.3f}")
    return f"{label} ({', '.join(parts)})" if parts else label


def _format_markdown_report(results: list[EvalResult], deep_think: bool) -> str:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    vram = _query_vram_usage()
    gpu_offload = _query_ollama_gpu_offload()
    passed = sum(1 for r in results if r.status == "PASS")
    ttft_vals = [r.ttft_sec for r in results if r.ttft_sec is not None]
    tps_vals = [r.tok_per_sec for r in results if r.tok_per_sec is not None]
    avg_ttft = (sum(ttft_vals) / len(ttft_vals)) if ttft_vals else 0.0
    avg_tps = (sum(tps_vals) / len(tps_vals)) if tps_vals else 0.0
    avg_total = (sum(r.total_sec for r in results) / len(results)) if results else 0.0

    lines = [
        "# LocalAI Real Benchmark Report",
        "",
        f"- **Thời gian**: {now_str}",
        f"- **Model**: `{get_model_name()}` (`num_ctx={get_num_ctx()}`)",
        f"- **Deep Think override**: `{'ON' if deep_think else 'OFF'}`",
        f"- **GPU / VRAM**: {vram}",
        f"- **Ollama GPU Offload**: {gpu_offload}",
        f"- **Tỷ lệ PASS**: **{passed}/{len(results)}**",
        f"- **Tốc độ sinh chữ trung bình**: **{avg_tps:.1f} tok/s**",
        f"- **TTFT trung bình**: **{avg_ttft:.2f}s**",
        f"- **Total Time trung bình**: **{avg_total:.2f}s**",
        "",
        "| Task | Category | Route | Router Source | Thinking | TTFT (s) | Speed (tok/s) | Total Time (s) | Tool Calls | Status | Note |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |",
    ]
    for r in results:
        ttft_cell = f"{r.ttft_sec:.2f}" if r.ttft_sec is not None else "N/A"
        tps_cell = f"{r.tok_per_sec:.1f}" if r.tok_per_sec is not None else "N/A"
        think_cell = "ON" if r.saw_thinking else "OFF"
        router_cell = _format_router_source(r)
        tools_cell = f"{len(r.tool_calls)} ({', '.join(r.tool_calls)})" if r.tool_calls else "0"
        lines.append(
            f"| `{r.task.task_id}` | {r.task.category} | `{r.route}` | `{router_cell}` | {think_cell} | "
            f"{ttft_cell} | {tps_cell} | {r.total_sec:.2f} | {tools_cell} | **{r.status}** | {r.note} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalAI Real Benchmark (TTFT & Total Time)")
    parser.add_argument(
        "--deep-think",
        action="store_true",
        help="Ép bật chế độ Thinking cho toàn bộ tác vụ để so sánh với mặc định.",
    )
    parser.add_argument(
        "--category",
        default="",
        help="Lọc nhóm tác vụ (phân tách bằng dấu phẩy): chat,rag,code,web,linux",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Đường dẫn tệp báo cáo Markdown (mặc định: logs/eval_report.md).",
    )
    args = parser.parse_args()

    selected = list(DEFAULT_TASKS)
    if args.category.strip():
        wanted = {c.strip().lower() for c in args.category.split(",") if c.strip()}
        selected = [t for t in selected if t.category.lower() in wanted]
        if not selected:
            print(f"Không có tác vụ nào khớp category: {args.category}")
            return 1

    out_path = Path(args.output) if args.output.strip() else None
    run_benchmark(selected, deep_think=args.deep_think, output_path=out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
