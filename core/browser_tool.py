from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import Any

from core.guardrails import PermissionGuardrails

# Phát hiện widget CAPTCHA hoặc form thẻ thanh toán ngay trên DOM trước khi cho phép tương tác
_DOM_CAPTCHA_SELECTORS = (
    'iframe[src*="recaptcha"]',
    'iframe[src*="hcaptcha"]',
    'iframe[src*="turnstile"]',
    'iframe[src*="challenges.cloudflare.com"]',
    ".g-recaptcha",
    ".h-captcha",
    ".cf-turnstile",
    "#cf-challenge-running",
)

_DOM_PAYMENT_SELECTORS = (
    'input[autocomplete="cc-number"]',
    'input[autocomplete="cc-csc"]',
    'input[name*="cardnumber" i]',
    'input[name*="card_number" i]',
    'iframe[src*="js.stripe.com"]',
    'iframe[src*="checkout.stripe.com"]',
    'iframe[src*="paypal.com/checkout"]',
)

_JS_SHELL_INDICATORS = (
    "enable javascript",
    "javascript is required",
    "you need to enable javascript",
    "please enable javascript",
    "loading...",
    "__next_data__",
)


def looks_like_js_rendered_shell(html_text: str, extracted_md: str) -> bool:
    """Nhận diện trang SPA/JS mà `requests.get` chỉ lấy được vỏ HTML rỗng hoặc yêu cầu bật JS."""
    clean_md = (extracted_md or "").strip()
    if len(clean_md) >= 350:
        return False
    low_html = (html_text or "").lower()
    low_md = clean_md.lower()
    if any(ind in low_md for ind in _JS_SHELL_INDICATORS):
        return True
    if len(clean_md) < 120 and ("<div id=\"root\"" in low_html or "<div id=\"app\"" in low_html or "<div id=\"__next\"" in low_html):
        return True
    return len(clean_md) < 60 and "<script" in low_html


class BrowserTool:
    """Đôi tay Trình duyệt JS dùng Playwright Chromium (Headless) kèm khóa an toàn Guardrails.

    - Mức Xanh (`read`, `screenshot`, `read_and_screenshot`): tự động lọc SSRF (chặn 127.0.0.1 / 192.168.x.x / file://),
      kể cả mọi chuyển hướng (redirect) và sub-request bên trong trang.
    - Mức Vàng (`interact`): bắt buộc qua thẻ duyệt trên Web UI trước khi click/điền form.
    - Mức Đỏ: cấm tuyệt đối vượt CAPTCHA hoặc thao tác trên trang thanh toán.
    """

    def __init__(self, guardrails: PermissionGuardrails) -> None:
        self.guardrails = guardrails

    @staticmethod
    def _sanitize_filename(name: str, default_ext: str) -> str:
        clean = Path(name).name.strip()
        clean = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", clean).strip("_")
        if not clean:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            clean = f"webpage_{ts}{default_ext}"
        if not clean.lower().endswith(default_ext):
            clean = f"{clean}{default_ext}"
        return clean

    @staticmethod
    def _html_to_markdown(html: str, url: str, title: str = "") -> str:
        from bs4 import BeautifulSoup  # type: ignore
        from markdownify import markdownify as md_conv  # type: ignore

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        body_md = md_conv(str(soup), heading_style="ATX").strip()
        # Gom nhiều dòng trống liên tiếp cho gọn token
        body_md = re.sub(r"\n{3,}", "\n\n", body_md)
        header = f"<!-- Nguồn gốc (Playwright JS): {url} -->\n"
        if title:
            header += f"# {title}\n\n"
        return f"{header}{body_md}".strip()

    def _assert_page_safe_for_interaction(self, page: Any, current_url: str) -> None:
        """Quét URL sau chuyển hướng và DOM thực tế để chặn cứng CAPTCHA / trang thanh toán."""
        self.guardrails.validate_browser_url(current_url, interactive=True)
        for sel in _DOM_CAPTCHA_SELECTORS:
            try:
                if page.locator(sel).count() > 0:
                    raise PermissionError(
                        f"MỨC ĐỎ — Phát hiện CAPTCHA / xác minh chống bot trên trang ({sel}). Dừng ngay lập tức."
                    )
            except PermissionError:
                raise
            except Exception:
                continue
        for sel in _DOM_PAYMENT_SELECTORS:
            try:
                if page.locator(sel).count() > 0:
                    raise PermissionError(
                        f"MỨC ĐỎ — Phát hiện biểu mẫu thanh toán / thẻ ngân hàng trên trang ({sel}). Cấm tự động tương tác."
                    )
            except PermissionError:
                raise
            except Exception:
                continue

    def _execute_actions(self, page: Any, actions: list[dict[str, Any]]) -> list[str]:
        logs: list[str] = []
        for idx, act in enumerate(actions, start=1):
            action_type = str(act.get("action") or act.get("type") or "").strip().lower()
            selector = str(act.get("selector") or "").strip()
            value = str(act.get("value") or act.get("text") or "")

            if action_type == "click":
                page.locator(selector).first.click(timeout=10000)
                logs.append(f"Bước {idx}: Đã click `{selector}`")
            elif action_type == "fill":
                page.locator(selector).first.fill(value, timeout=10000)
                logs.append(f"Bước {idx}: Đã điền `{selector}`")
            elif action_type == "press":
                key = value or "Enter"
                if selector:
                    page.locator(selector).first.press(key, timeout=10000)
                else:
                    page.keyboard.press(key)
                logs.append(f"Bước {idx}: Đã nhấn phím `{key}`")
            elif action_type == "select":
                page.locator(selector).first.select_option(value, timeout=10000)
                logs.append(f"Bước {idx}: Đã chọn `{value}` tại `{selector}`")
            else:
                raise ValueError(f"Thao tác trình duyệt không hỗ trợ: '{action_type}' (hỗ trợ: click, fill, press, select).")

            page.wait_for_timeout(600)
            self._assert_page_safe_for_interaction(page, page.url)
        return logs

    def browse_url(
        self,
        url: str,
        mode: str = "read",
        screenshot_name: str = "",
        output_md_name: str = "",
        wait_ms: int = 1500,
        full_page: bool = False,
        actions: list[dict[str, Any]] | None = None,
        timeout_ms: int = 30000,
    ) -> dict[str, Any]:
        """Truy cập trang web bằng Playwright Chromium Headless với khóa an toàn Guardrails.

        Returns dict với các khóa: `url`, `title`, `markdown`, `md_path`, `screenshot_path`, `screenshot_rel`, `action_logs`.
        """
        chosen_mode = (mode or "read").strip().lower()
        if chosen_mode not in {"read", "screenshot", "read_and_screenshot", "interact"}:
            raise ValueError(f"Chế độ trình duyệt không hợp lệ: {chosen_mode}")

        is_interactive = chosen_mode == "interact" or bool(actions)
        if is_interactive:
            self.guardrails.validate_browser_interaction(url, actions or [])
        else:
            self.guardrails.validate_browser_url(url, interactive=False)

        try:
            from playwright.sync_api import sync_playwright  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Chưa cài gói `playwright`. Hãy chạy `.venv/bin/pip install playwright && .venv/bin/playwright install chromium`."
            ) from exc

        wait_clamped = max(200, min(int(wait_ms or 1500), 10000))
        action_logs: list[str] = []
        title = ""
        final_url = url
        html_content = ""
        screenshot_path: Path | None = None
        screenshot_rel: str | None = None

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                ],
            )
            try:
                context = browser.new_context(
                    viewport={"width": 1366, "height": 860},
                    user_agent=(
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                    ),
                )
                page = context.new_page()

                # Chặn SSRF cho mọi request / redirect phát sinh bên trong trang
                def _ssrf_route_guard(route: Any) -> None:
                    req_url = route.request.url
                    if req_url.startswith(("data:", "blob:", "about:")):
                        route.continue_()
                        return
                    try:
                        self.guardrails.validate_browser_url(req_url, interactive=False, resolve_dns=True)
                        route.continue_()
                    except PermissionError:
                        route.abort("blockedbyclient")

                page.route("**/*", _ssrf_route_guard)
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                try:
                    page.wait_for_load_state("networkidle", timeout=min(8000, timeout_ms))
                except Exception:
                    pass
                page.wait_for_timeout(wait_clamped)

                final_url = page.url
                # Kiểm tra lại URL sau khi chuyển hướng
                self.guardrails.validate_browser_url(final_url, interactive=is_interactive)

                if is_interactive and actions:
                    self._assert_page_safe_for_interaction(page, final_url)
                    action_logs = self._execute_actions(page, actions)
                    final_url = page.url

                title = (page.title() or "").strip()
                html_content = page.content()

                if chosen_mode in {"screenshot", "read_and_screenshot"} or bool(screenshot_name):
                    safe_png = self._sanitize_filename(screenshot_name, ".png")
                    screenshot_path = self.guardrails.assert_in_sandbox(safe_png)
                    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(screenshot_path), full_page=bool(full_page))
                    screenshot_rel = screenshot_path.relative_to(self.guardrails.sandbox_root).as_posix()
            finally:
                browser.close()

        markdown = self._html_to_markdown(html_content, final_url, title=title)
        md_path: Path | None = None
        if chosen_mode in {"read", "read_and_screenshot", "interact"} and markdown:
            safe_md = self._sanitize_filename(output_md_name or "browser_page.md", ".md")
            md_path = self.guardrails.assert_in_sandbox(safe_md)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(markdown, encoding="utf-8")

        return {
            "url": final_url,
            "title": title,
            "markdown": markdown,
            "md_path": md_path,
            "screenshot_path": screenshot_path,
            "screenshot_rel": screenshot_rel,
            "action_logs": action_logs,
        }
