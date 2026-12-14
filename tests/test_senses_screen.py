"""Unit tests for beyond.senses.screen."""

from __future__ import annotations

import pytest

from beyond.senses import (
    DEFAULT_DENY_PATTERNS,
    PrivacyCheckResult,
    ScreenPrivacyGuard,
    ScreenSnapshot,
    capture_screen_context,
    make_screen_describe_tool,
)
from beyond.tools.meta import get_tool_meta


def test_dataclasses_are_frozen_and_slotted() -> None:
    res = PrivacyCheckResult(blocked=True, reason="test")
    assert hasattr(PrivacyCheckResult, "__slots__")
    with pytest.raises(AttributeError):
        res.blocked = False  # type: ignore[misc]

    snap = ScreenSnapshot(
        window_title="Notes.txt",
        process_name="notepad.exe",
        summary="Active window 'Notes.txt'",
    )
    assert hasattr(ScreenSnapshot, "__slots__")
    assert snap.untrusted is True
    with pytest.raises(AttributeError):
        snap.untrusted = False  # type: ignore[misc]


@pytest.mark.parametrize(
    ("title", "process"),
    [
        ("1Password", "1Password.exe"),
        ("My Vault - Bitwarden", "chrome.exe"),
        ("KeePassXC - Passwords", "KeePassXC.exe"),
        ("LastPass Vault", "msedge.exe"),
        ("New Tab - Google Chrome (Incognito)", "chrome.exe"),
        ("InPrivate - Microsoft Edge", "msedge.exe"),
        ("Chase Online Banking - Account Summary", "chrome.exe"),
        ("Sign in to your account", "msedge.exe"),
        ("Enter OTP Verification Code", "firefox.exe"),
        ("Log In - GitHub", "chrome.exe"),
        ("Master Password Required", "app.exe"),
        ("Normal Title", "1password.exe"),
    ],
)
def test_privacy_guard_blocks_sensitive_windows_and_processes(
    title: str,
    process: str,
) -> None:
    assert len(DEFAULT_DENY_PATTERNS) > 0
    guard = ScreenPrivacyGuard()
    result = guard.check(window_title=title, process_name=process)
    assert result.blocked is True
    assert result.reason


def test_privacy_guard_blocks_password_field_focus() -> None:
    guard = ScreenPrivacyGuard()
    result = guard.check(
        window_title="Untitled - Notepad",
        process_name="notepad.exe",
        focused_control_is_password=True,
    )
    assert result.blocked is True
    assert "password" in result.reason.lower()


def test_privacy_guard_extra_denylist_and_allowed_window() -> None:
    guard = ScreenPrivacyGuard(extra_denylist=["[secret", r"acme\s+payroll"])

    blocked = guard.check(window_title="Q4 [secret] Sheet", process_name="excel.exe")
    assert blocked.blocked is True

    blocked_regex = guard.check(window_title="Acme Payroll Portal", process_name="chrome.exe")
    assert blocked_regex.blocked is True

    allowed = guard.check(
        window_title="screen.py - beyond - Visual Studio Code",
        process_name="Code.exe",
        focused_control_is_password=False,
    )
    assert allowed.blocked is False
    assert allowed.reason == ""


def test_capture_screen_context_blocks_and_never_returns_snapshot() -> None:
    result = capture_screen_context(
        window_fn=lambda: ("Vault - Bitwarden", "Bitwarden.exe"),
        uia_fn=lambda: {"summary": "Secret vault contents"},
    )
    assert isinstance(result, PrivacyCheckResult)
    assert result.blocked is True


def test_capture_screen_context_blocks_on_uia_password_focus() -> None:
    result = capture_screen_context(
        window_fn=lambda: ("Settings", "ApplicationFrameHost.exe"),
        uia_fn=lambda: {"focused_control_is_password": True, "text": "hunter2"},
    )
    assert isinstance(result, PrivacyCheckResult)
    assert result.blocked is True


def test_capture_screen_context_allows_window_and_marks_untrusted() -> None:
    result = capture_screen_context(
        window_fn=lambda: ("README.md - Visual Studio Code", "Code.exe"),
        uia_fn=lambda: {
            "focused_control_is_password": False,
            "controls": ["Explorer", "Editor", "Terminal"],
            "text": "Beyond project documentation",
        },
    )
    assert isinstance(result, ScreenSnapshot)
    assert result.untrusted is True
    assert result.window_title == "README.md - Visual Studio Code"
    assert result.process_name == "Code.exe"
    assert "Beyond project documentation" in result.summary
    assert "Explorer" in result.summary


def test_capture_screen_context_defaults_safe_without_pywinauto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import beyond.senses.screen as screen_mod

    monkeypatch.setattr(screen_mod, "_default_window_fn", lambda: ("Terminal", "wt.exe"))
    result = capture_screen_context()
    assert isinstance(result, ScreenSnapshot)
    assert result.untrusted is True
    assert result.window_title == "Terminal"
    assert result.process_name == "wt.exe"


def test_make_screen_describe_tool_metadata_and_output() -> None:
    allowed_tool = make_screen_describe_tool(
        window_fn=lambda: ("main.py - beyond", "Code.exe"),
        uia_fn=lambda: {"summary": "Editing main.py"},
    )
    meta = get_tool_meta(allowed_tool)
    assert meta is not None
    assert meta.name == "screen_describe"
    assert meta.tier == 0
    assert meta.group == "vision"
    assert meta.timeout == 15.0

    output = allowed_tool()
    assert "UNTRUSTED" in output
    assert "main.py - beyond" in output
    assert "Editing main.py" in output

    blocked_tool = make_screen_describe_tool(
        window_fn=lambda: ("Incognito Tab", "chrome.exe"),
        uia_fn=lambda: {"summary": "Should not appear"},
    )
    blocked_output = blocked_tool()
    assert "BLOCKED" in blocked_output
    assert "Should not appear" not in blocked_output
