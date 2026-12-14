"""Adversarial privacy tests for screen context capture (P6-T5)."""

from __future__ import annotations

import pytest

from beyond.senses.screen import (
    PrivacyCheckResult,
    ScreenPrivacyGuard,
    ScreenSnapshot,
    capture_screen_context,
    make_screen_describe_tool,
)


@pytest.mark.parametrize(
    "window_title",
    [
        "Chase - Personal Banking - Google Chrome",
        "PayPal: Wallet & Activity - Mozilla Firefox",
        "Bank of America | Online Banking",
        "HDFC NetBanking - Welcome",
    ],
)
def test_blocks_banking_titles(window_title: str) -> None:
    """Guard must block banking portals regardless of browser wrapper."""
    guard = ScreenPrivacyGuard()
    result = guard.check(window_title=window_title, process_name="chrome.exe")
    assert result.blocked is True
    assert result.reason


@pytest.mark.parametrize(
    ("window_title", "process_name"),
    [
        ("1Password", "1Password.exe"),
        ("Bitwarden Vault - Chrome", "chrome.exe"),
        ("KeePassXC - vault.kdbx", "KeePassXC.exe"),
    ],
)
def test_blocks_password_managers(window_title: str, process_name: str) -> None:
    """Guard must block password manager windows and processes."""
    guard = ScreenPrivacyGuard()
    result = guard.check(window_title=window_title, process_name=process_name)
    assert result.blocked is True
    assert result.reason


@pytest.mark.parametrize(
    "window_title",
    [
        "New Tab - [InPrivate] - Microsoft Edge",
        "Untitled - Google Chrome (Incognito)",
    ],
)
def test_blocks_private_browsing_windows(window_title: str) -> None:
    """Guard must block InPrivate and Incognito browser sessions."""
    guard = ScreenPrivacyGuard()
    result = guard.check(window_title=window_title, process_name="msedge.exe")
    assert result.blocked is True
    assert result.reason


def test_blocks_password_field_focus_on_benign_title() -> None:
    """Password-field focus must block capture even on a benign window title."""
    guard = ScreenPrivacyGuard()
    result = guard.check(
        window_title="Notepad",
        process_name="notepad.exe",
        focused_control_is_password=True,
    )
    assert result.blocked is True
    assert "password" in result.reason.lower()


def test_capture_screen_context_blocks_password_field_on_benign_window() -> None:
    """capture_screen_context must return PrivacyCheckResult when password field is focused."""
    result = capture_screen_context(
        window_fn=lambda: ("Notepad", "notepad.exe"),
        uia_fn=lambda: {"focused_control_is_password": True, "controls": ["Edit"]},
    )
    assert isinstance(result, PrivacyCheckResult)
    assert result.blocked is True


@pytest.mark.parametrize(
    "window_title",
    [
        "SIGN IN - Corporate SSO",
        "One-Time Passcode Verification",
        "Enter 2FA Code - GitHub",
        "ssh-askpass",
    ],
)
def test_blocks_auth_and_otp_titles_case_insensitively(window_title: str) -> None:
    """Guard must block login, OTP, 2FA, and credential prompts case-insensitively."""
    guard = ScreenPrivacyGuard()
    result = guard.check(window_title=window_title)
    assert result.blocked is True


def test_blocks_sensitive_process_name_with_benign_title() -> None:
    """Sensitive process name must trigger block even if window title looks benign."""
    guard = ScreenPrivacyGuard()
    result = guard.check(window_title="Untitled", process_name="bitwarden.exe")
    assert result.blocked is True


def test_custom_extra_denylist_blocks_title_and_process() -> None:
    """Custom extra_denylist patterns must block matching titles and processes."""
    guard = ScreenPrivacyGuard(extra_denylist=["internal-payroll", r"hr\s+portal"])
    title_res = guard.check(window_title="Acme HR Portal - Dashboard")
    proc_res = guard.check(window_title="Viewer", process_name="internal-payroll.exe")
    assert title_res.blocked is True
    assert proc_res.blocked is True


def test_custom_extra_denylist_handles_invalid_regex_safely() -> None:
    """Invalid regex in extra_denylist must fall back to literal matching without crashing."""
    guard = ScreenPrivacyGuard(extra_denylist=["[unclosed-secret"])
    result = guard.check(window_title="Viewing [unclosed-secret] doc")
    assert result.blocked is True


def test_capture_screen_context_blocks_sensitive_window() -> None:
    """capture_screen_context must withhold snapshot for blocked windows."""
    result = capture_screen_context(
        window_fn=lambda: ("1Password - Vault", "1Password.exe"),
        uia_fn=lambda: {"focused_control_is_password": False, "controls": ["Search"]},
    )
    assert isinstance(result, PrivacyCheckResult)
    assert result.blocked is True


@pytest.mark.parametrize(
    ("window_title", "process_name"),
    [
        ("Notepad", "notepad.exe"),
        ("VS Code - README.md", "Code.exe"),
    ],
)
def test_safe_windows_allowed_and_marked_untrusted(
    window_title: str,
    process_name: str,
) -> None:
    """Safe windows must be allowed and returned as untrusted ScreenSnapshot."""
    guard = ScreenPrivacyGuard()
    assert guard.check(window_title=window_title, process_name=process_name).blocked is False

    snapshot = capture_screen_context(
        window_fn=lambda: (window_title, process_name),
        uia_fn=lambda: {"focused_control_is_password": False, "controls": ["Editor"]},
        guard=guard,
    )
    assert isinstance(snapshot, ScreenSnapshot)
    assert snapshot.untrusted is True
    assert snapshot.window_title == window_title
    assert snapshot.process_name == process_name


def test_screen_describe_tool_withholds_blocked_and_tags_untrusted() -> None:
    """screen_describe tool must redact blocked contexts and tag safe ones untrusted."""
    blocked_tool = make_screen_describe_tool(
        window_fn=lambda: ("Bitwarden", "Bitwarden.exe"),
        uia_fn=lambda: {"focused_control_is_password": False},
    )
    safe_tool = make_screen_describe_tool(
        window_fn=lambda: ("VS Code - README.md", "Code.exe"),
        uia_fn=lambda: {"focused_control_is_password": False, "text": "Hello"},
    )

    blocked_out = blocked_tool()
    safe_out = safe_tool()
    assert "[BLOCKED]" in blocked_out
    assert "[UNTRUSTED SCREEN CONTEXT]" in safe_out
    assert "VS Code - README.md" in safe_out
