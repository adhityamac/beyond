"""Live stateful browser automation tools (navigate, click, type) via optional Playwright."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from beyond.tools.meta import tool
from beyond.tools.web_reader import validate_public_url

__all__ = ["BrowserSession", "make_browser_control_tools"]


class BrowserSession:
    """Lazy, reusable headless Playwright browser session."""

    def __init__(self) -> None:
        self._pw: Any = None
        self._browser: Any = None
        self._page: Any = None

    def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)
        self._page = self._browser.new_page()
        return self._page

    def navigate(self, url: str) -> str:
        safe_url = validate_public_url(url)
        page = self._ensure_page()
        page.goto(safe_url, wait_until="domcontentloaded", timeout=15000)
        return f"Navigated to {safe_url} (title: {page.title()})"

    def click(self, selector: str) -> str:
        page = self._ensure_page()
        page.click(selector, timeout=10000)
        return f"Clicked '{selector}'."

    def type_text(self, selector: str, text: str) -> str:
        page = self._ensure_page()
        page.fill(selector, text, timeout=10000)
        return f"Typed into '{selector}'."

    def close(self) -> None:
        for obj, method in ((self._browser, "close"), (self._pw, "stop")):
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass
        self._page = None
        self._browser = None
        self._pw = None


def make_browser_control_tools(
    session: BrowserSession | None = None,
) -> tuple[Callable[..., str], Callable[..., str], Callable[..., str]]:
    """Create live browser navigation and interaction tools."""
    sess = session or BrowserSession()

    @tool(tier=1, group="web", timeout=20.0)
    def browser_navigate(url: str) -> str:
        """Navigate the live headless browser to a public http/https URL."""
        try:
            return sess.navigate(url)
        except ValueError as exc:
            return f"Access denied: {exc}"
        except ImportError:
            return "Playwright is not installed. Install with `pip install beyond[browser]`."
        except Exception as exc:
            return f"Browser navigate error: {exc}"

    @tool(tier=2, group="web", timeout=15.0)
    def browser_click(selector: str, confirm: bool = False) -> str:
        """Click an element matching ``selector`` on the current browser page (Tier-2)."""
        if not confirm:
            return f"CONFIRM_REQUIRED: Click browser element '{selector}'?"
        try:
            return sess.click(selector)
        except ImportError:
            return "Playwright is not installed. Install with `pip install beyond[browser]`."
        except Exception as exc:
            return f"Browser click error: {exc}"

    @tool(tier=2, group="web", timeout=15.0)
    def browser_type(selector: str, text: str, confirm: bool = False) -> str:
        """Type ``text`` into an element matching ``selector`` (Tier-2)."""
        if not confirm:
            return f"CONFIRM_REQUIRED: Type into browser element '{selector}'?"
        try:
            return sess.type_text(selector, text)
        except ImportError:
            return "Playwright is not installed. Install with `pip install beyond[browser]`."
        except Exception as exc:
            return f"Browser type error: {exc}"

    return browser_navigate, browser_click, browser_type
