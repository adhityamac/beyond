"""Tests for beyond.tools.comms WhatsApp prefill and DuckDuckGo search tools."""

from __future__ import annotations

import builtins
import sys
import types
import webbrowser

import pytest

from beyond.tools.comms import make_web_search_tool, whatsapp_prefill
from beyond.tools.meta import get_tool_meta


def test_whatsapp_prefill_formats_and_encodes_valid_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """whatsapp_prefill strips formatting, encodes message, and does not open browser."""
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **kw: opened.append(url))

    url = whatsapp_prefill("+1 (555) 123-4567", "Hello, world! & 100%")
    assert url == "https://wa.me/15551234567?text=Hello%2C%20world%21%20%26%20100%25"
    assert opened == []


def test_whatsapp_prefill_accepts_minimum_seven_digits_and_empty_message() -> None:
    """whatsapp_prefill accepts 7-digit numbers and empty message strings."""
    assert whatsapp_prefill("123-4567", "") == "https://wa.me/1234567?text="
    assert whatsapp_prefill("+91.98765.43210", "Hi") == "https://wa.me/919876543210?text=Hi"


@pytest.mark.parametrize(
    "bad_phone",
    [
        "",
        "   ",
        "123456",
        "+1 (555) 12",
        "abc1234567",
        "phone-number",
    ],
)
def test_whatsapp_prefill_rejects_invalid_phone(bad_phone: str) -> None:
    """whatsapp_prefill raises ValueError for invalid or too-short phone numbers."""
    with pytest.raises(ValueError):
        whatsapp_prefill(bad_phone, "hello")


def test_whatsapp_prefill_rejects_non_string_message() -> None:
    """whatsapp_prefill raises ValueError when message is not a string."""
    with pytest.raises(ValueError):
        whatsapp_prefill("1234567", None)  # type: ignore[arg-type]


def test_ddgs_search_with_mocked_search_fn() -> None:
    """ddgs_search formats mocked results and prefixes with [UNTRUSTED_WEB_RESULTS]."""
    calls: list[tuple[str, int]] = []

    def fake_search(query: str, max_results: int) -> list[dict[str, str]]:
        calls.append((query, max_results))
        return [
            {
                "title": "Python Docs",
                "href": "https://docs.python.org/3/",
                "body": "Official Python documentation.",
            },
            {
                "title": "Pytest",
                "url": "https://docs.pytest.org/",
                "snippet": "Simple powerful testing.",
            },
        ]

    search = make_web_search_tool(search_fn=fake_search)
    output = search("  python testing  ", max_results=3)

    assert calls == [("python testing", 3)]
    assert output.startswith("[UNTRUSTED_WEB_RESULTS]")
    assert "1. Python Docs" in output
    assert "URL: https://docs.python.org/3/" in output
    assert "Official Python documentation." in output
    assert "2. Pytest" in output
    assert "URL: https://docs.pytest.org/" in output


def test_ddgs_search_empty_results() -> None:
    """ddgs_search still includes [UNTRUSTED_WEB_RESULTS] when no results match."""
    search = make_web_search_tool(search_fn=lambda q, n: [])
    output = search("obscure query")
    assert output.startswith("[UNTRUSTED_WEB_RESULTS]")
    assert "No results found" in output


@pytest.mark.parametrize("empty_query", ["", "   ", "\n\t"])
def test_ddgs_search_empty_query(empty_query: str) -> None:
    """ddgs_search returns a clear message on empty or whitespace queries."""
    called = False

    def fake_search(q: str, n: int) -> list[dict[str, str]]:
        nonlocal called
        called = True
        return []

    search = make_web_search_tool(search_fn=fake_search)
    output = search(empty_query)
    assert "empty" in output.lower()
    assert not called


def test_ddgs_search_offline_fallback_when_missing_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ddgs_search returns a graceful offline fallback when ddgs is unavailable."""
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name in {"ddgs", "duckduckgo_search"}:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "ddgs", raising=False)
    monkeypatch.delitem(sys.modules, "duckduckgo_search", raising=False)

    search = make_web_search_tool()
    output = search("weather today")
    assert "offline" in output.lower() or "unavailable" in output.lower()


def test_ddgs_search_uses_ddgs_module_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ddgs_search uses installed ddgs.DDGS when search_fn is None."""

    class FakeDDGS:
        def __enter__(self) -> FakeDDGS:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def text(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
            return [{"title": f"Result for {query}", "href": "https://example.com", "body": "ok"}]

    fake_mod = types.SimpleNamespace(DDGS=FakeDDGS)
    monkeypatch.setitem(sys.modules, "ddgs", fake_mod)

    search = make_web_search_tool()
    output = search("beyond assistant", max_results=2)
    assert output.startswith("[UNTRUSTED_WEB_RESULTS]")
    assert "Result for beyond assistant" in output


def test_comms_tool_metadata() -> None:
    """Verify @tool metadata for whatsapp_prefill and ddgs_search."""
    wa_meta = get_tool_meta(whatsapp_prefill)
    assert wa_meta is not None
    assert wa_meta.name == "whatsapp_prefill"
    assert wa_meta.tier == 1
    assert wa_meta.group == "comms"
    assert wa_meta.timeout == 10.0

    ddgs_tool = make_web_search_tool()
    ddgs_meta = get_tool_meta(ddgs_tool)
    assert ddgs_meta is not None
    assert ddgs_meta.name == "ddgs_search"
    assert ddgs_meta.tier == 0
    assert ddgs_meta.group == "web"
    assert ddgs_meta.timeout == 15.0
