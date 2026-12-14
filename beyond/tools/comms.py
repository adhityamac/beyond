"""Communication and web search tools for Beyond."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

from beyond.tools.meta import tool

__all__ = ["make_web_search_tool", "whatsapp_prefill"]

_PHONE_FORMAT_RE = re.compile(r"[\s\-\(\)\+\.]+")
_MIN_PHONE_DIGITS = 7
_UNTRUSTED_PREFIX = "[UNTRUSTED_WEB_RESULTS]"


def _normalize_phone(phone: str) -> str:
    """Strip common phone formatting and validate at least 7 digits."""
    if not isinstance(phone, str):
        raise ValueError("Phone number must be a string.")
    cleaned = _PHONE_FORMAT_RE.sub("", phone.strip())
    if not cleaned.isdigit() or len(cleaned) < _MIN_PHONE_DIGITS:
        raise ValueError(
            f"Invalid phone number: must contain at least {_MIN_PHONE_DIGITS} digits."
        )
    return cleaned


@tool(tier=1, group="comms", timeout=10.0)
def whatsapp_prefill(phone: str, message: str) -> str:
    """Build a WhatsApp click-to-chat URL without sending or opening a browser.

    Args:
        phone: Recipient phone number (formatting characters are stripped).
        message: Message text to URL-encode into the prefill link.

    Returns:
        A ``https://wa.me/<digits>?text=<encoded>`` URL string.

    Raises:
        ValueError: If ``phone`` has fewer than 7 digits or invalid characters,
            or if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise ValueError("Message must be a string.")
    digits = _normalize_phone(phone)
    encoded = quote(message, safe="")
    return f"https://wa.me/{digits}?text={encoded}"


def _import_ddgs_class() -> Any | None:
    """Return the ``DDGS`` class from ``ddgs`` or ``duckduckgo_search``, if installed."""
    for module_name in ("ddgs", "duckduckgo_search"):
        try:
            mod = importlib.import_module(module_name)
        except ImportError:
            continue
        ddgs_cls = getattr(mod, "DDGS", None)
        if ddgs_cls is not None:
            return ddgs_cls
    return None


def _default_ddgs_search(query: str, max_results: int) -> list[dict[str, str]]:
    """Run a DuckDuckGo text search using ``ddgs`` or ``duckduckgo_search``."""
    ddgs_cls = _import_ddgs_class()
    if ddgs_cls is None:
        raise RuntimeError(
            "Offline or missing dependency: neither 'ddgs' nor 'duckduckgo_search' is installed."
        )
    with ddgs_cls() as client:
        raw = client.text(query, max_results=max_results)
        return list(raw) if raw else []


def _format_search_results(
    query: str,
    results: list[dict[str, str]],
    max_results: int,
) -> str:
    """Format search results with an explicit untrusted-content prefix."""
    if not results:
        return f"{_UNTRUSTED_PREFIX}\nNo results found for: {query}"

    lines = [_UNTRUSTED_PREFIX]
    for idx, item in enumerate(results[:max_results], start=1):
        title = str(item.get("title") or "Untitled").strip()
        url = str(
            item.get("href") or item.get("url") or item.get("link") or ""
        ).strip()
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        entry = f"{idx}. {title}"
        if url:
            entry += f"\n   URL: {url}"
        if snippet:
            entry += f"\n   {snippet}"
        lines.append(entry)
    return "\n".join(lines)


def make_web_search_tool(
    search_fn: Callable[[str, int], list[dict[str, str]]] | None = None,
) -> Callable[[str, int], str]:
    """Create a ``ddgs_search`` tool callable with optional custom search backend.

    Args:
        search_fn: Optional callable ``(query, max_results) -> list[dict[str, str]]``.
            When omitted, falls back to ``ddgs`` / ``duckduckgo_search`` if available.

    Returns:
        A ``@tool``-decorated ``ddgs_search(query, max_results=5)`` function.
    """

    @tool(tier=0, group="web", timeout=15.0)
    def ddgs_search(query: str, max_results: int = 5) -> str:
        """Search the web using DuckDuckGo and return untrusted text results.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return (default 5).
        """
        clean_query = query.strip() if isinstance(query, str) else ""
        if not clean_query:
            return "Search query must not be empty."

        limit = max(1, min(int(max_results), 20))
        backend = search_fn if search_fn is not None else _default_ddgs_search
        try:
            results = backend(clean_query, limit)
        except Exception as exc:
            return f"Web search unavailable (offline fallback): {exc}"

        return _format_search_results(clean_query, results, limit)

    return ddgs_search
