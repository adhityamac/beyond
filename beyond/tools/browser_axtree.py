"""Browser accessibility-tree extraction tool using optional Playwright."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from html.parser import HTMLParser
from typing import Any

import httpx

from beyond.tools.meta import tool
from beyond.tools.web_reader import validate_public_url

__all__ = ["format_axtree", "make_browser_axtree_tool"]

_MAX_AXTREE_CHARS = 8000
_MAX_DEPTH_LIMIT = 20
_UNTRUSTED_PREFIX = "[UNTRUSTED_WEB_RESULTS]"


def format_axtree(
    node: Mapping[str, Any] | None,
    *,
    max_depth: int = 10,
    max_chars: int = _MAX_AXTREE_CHARS,
) -> str:
    """Format a Playwright accessibility-tree dict into a bounded indented outline."""
    if not node:
        return "No accessibility tree available."

    depth_limit = max(1, min(_MAX_DEPTH_LIMIT, int(max_depth)))
    lines: list[str] = []
    total_chars = 0

    def _walk(curr: Mapping[str, Any], depth: int) -> None:
        nonlocal total_chars
        if depth > depth_limit or total_chars >= max_chars:
            return
        role = str(curr.get("role", "") or "").strip()
        name = str(curr.get("name", "") or "").strip()
        value = curr.get("value")
        parts: list[str] = []
        if role:
            parts.append(f"[{role}]")
        if name:
            parts.append(f'"{name}"')
        if value not in (None, ""):
            parts.append(f"value={value!r}")
        if curr.get("disabled"):
            parts.append("(disabled)")
        if curr.get("checked") is True:
            parts.append("(checked)")
        if parts:
            line = f"{'  ' * depth}{' '.join(parts)}"
            if total_chars + len(line) + 1 > max_chars:
                lines.append("... [truncated]")
                total_chars = max_chars
                return
            lines.append(line)
            total_chars += len(line) + 1
        for child in curr.get("children") or ():
            if isinstance(child, Mapping):
                _walk(child, depth + 1)

    _walk(node, 0)
    return "\n".join(lines) if lines else "No accessibility tree available."


def _http_axtree_fallback(url: str, timeout_s: float = 10.0) -> Mapping[str, Any]:
    """Extract a lightweight accessibility tree from static HTML via httpx."""
    resp = httpx.get(url, timeout=timeout_s, follow_redirects=False)
    resp.raise_for_status()
    nodes: list[dict[str, Any]] = []
    title = ""
    active_tag: str | None = None
    buf: list[str] = []
    tag_roles = {"h1": "heading", "h2": "heading", "h3": "heading", "a": "link", "button": "button"}

    class _AXParser(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            nonlocal active_tag
            t = tag.lower()
            if t in {"title", *tag_roles}:
                active_tag = t
                buf.clear()
            elif t in {"input", "textarea", "select"}:
                attr_map = dict(attrs)
                label = str(attr_map.get("aria-label") or attr_map.get("placeholder") or attr_map.get("name") or "")
                nodes.append({"role": "textbox" if t != "select" else "combobox", "name": label})

        def handle_data(self, data: str) -> None:
            if active_tag is not None:
                buf.append(data)

        def handle_endtag(self, tag: str) -> None:
            nonlocal active_tag, title
            t = tag.lower()
            if t == active_tag:
                text = " ".join("".join(buf).split())
                if t == "title" and text:
                    title = text
                elif t in tag_roles and text:
                    nodes.append({"role": tag_roles[t], "name": text[:120]})
                active_tag = None
                buf.clear()

    _AXParser().feed(resp.text[:100_000])
    return {"role": "WebArea", "name": title or url, "children": nodes[:100]}


def _playwright_snapshot(url: str, timeout_ms: int = 12000) -> Mapping[str, Any] | None:
    """Load ``url`` in headless Chromium via Playwright and return its AXTree snapshot."""
    from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            return page.accessibility.snapshot()
        finally:
            browser.close()


def make_browser_axtree_tool(
    *,
    snapshot_fn: Callable[[str], Mapping[str, Any] | None] | None = None,
) -> Callable[[str, int], str]:
    """Create the ``browser_axtree`` tool with SSRF validation and bounded output."""

    @tool(tier=1, group="web", timeout=20.0)
    def browser_axtree(url: str, max_depth: int = 10) -> str:
        """Inspect a public web page's accessibility tree (roles, names, values).

        Args:
            url: Public http/https URL to inspect.
            max_depth: Maximum accessibility tree depth (1-20, default 10).
        """
        try:
            safe_url = validate_public_url(url)
        except ValueError as exc:
            return f"Access denied: {exc}"

        fetch = snapshot_fn or _playwright_snapshot
        try:
            snapshot = fetch(safe_url)
        except ImportError:
            try:
                snapshot = _http_axtree_fallback(safe_url)
            except Exception as exc:
                return f"Browser AXTree fallback error: {exc}"
        except Exception as exc:
            return f"Browser AXTree error: {exc}"

        formatted = format_axtree(snapshot, max_depth=max_depth)
        return f"{_UNTRUSTED_PREFIX}\nURL: {safe_url}\n{formatted}"

    return browser_axtree
