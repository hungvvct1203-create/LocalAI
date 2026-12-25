from __future__ import annotations

import argparse
import sys

from config.settings import PROJECT_ROOT, get_model_name, verify_ollama_env
from core.orchestrator import MultiAgentOrchestrator
from core.process_lifecycle import ScopedProcessGuard


def print_startup_banner() -> None:
    env_status = verify_ollama_env()
    all_ok = all(ok for _, ok in env_status.values())
    vram_tag = "16GB VRAM Tối ưu" if all_ok else "Kiểm tra lại cấu hình VRAM"
    print("────────────────────────────────────────────────────────────")
    print(f" ✦ LocalAI — {get_model_name()} ({vram_tag} · {PROJECT_ROOT})")
    print("   Trò chuyện hoặc giao việc tự nhiên ('clear' xóa nhớ, 'exit' thoát)")
    print("────────────────────────────────────────────────────────────")


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalAI Assistant")
    parser.add_argument("--strict", action="store_true", help="Bật chế độ duyệt form Action Brief 4 dòng")
    parser.add_argument("prompt", nargs="*", help="Yêu cầu một lần (bỏ trống để vào chế độ chat)")
    args = parser.parse_args()

    print_startup_banner()
    orchestrator = MultiAgentOrchestrator(strict_brief=args.strict)

    if args.prompt:
        req = " ".join(args.prompt)
        print(orchestrator.handle_request(req))
        return 0

    lifecycle = ScopedProcessGuard(PROJECT_ROOT)
    lifecycle.setup()
    lifecycle.ensure_ollama_bound()

    try:
        while True:
            try:
                user_input = input("\nBạn: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nĐang tắt tiến trình ngầm và thoát...")
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print("Đang tắt tiến trình ngầm và thoát...")
                break
            if user_input.lower() in {"clear", "reset"}:
                orchestrator.clear_history()
                print("Đã làm mới lịch sử trò chuyện.")
                continue
            try:
                result = orchestrator.handle_request(user_input)
                print(f"\nAI: {result}")
            except Exception as exc:
                print(f"\n[Lỗi]: {exc}", file=sys.stderr)
    finally:
        lifecycle.shutdown_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
