"""Privacy-guarded active-window and UIA screen context capture."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import re
from collections.abc import Callable, Sequence
from typing import Any

from beyond.tools.meta import tool

DEFAULT_DENY_PATTERNS: tuple[str, ...] = (
    # Password managers
    r"1password",
    r"bitwarden",
    r"keepass",
    r"lastpass",
    r"dashlane",
    r"proton\s*pass",
    # Private browsing
    r"incognito",
    r"inprivate",
    r"private\s+browsing",
    r"private\s+window",
    # Banking & financial
    r"\bbank\b",
    r"banking",
    r"\bhdfc\b",
    r"\bchase\b",
    r"\bwells\s*fargo\b",
    r"\bbank\s+of\s+america\b",
    r"\bcitibank\b",
    r"\bpaypal\b",
    r"\bvenmo\b",
    r"\bcredit\s+card\b",
    r"\bchecking\s+account\b",
    r"\bsavings\s+account\b",
    # Auth, login, OTP, and password fields
    r"\blog\s*in\b",
    r"\bsign\s*in\b",
    r"\bauthenticate\b",
    r"\bauthentication\b",
    r"\botp\b",
    r"\bone[- ]time\s+pass",
    r"\b2fa\b",
    r"\bmfa\b",
    r"\bpassword\b",
    r"\bpasscode\b",
    r"\bcredential",
    r"\bssh[- ]?askpass\b",
)


def _compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a case-insensitive regex pattern, escaping on syntax errors."""
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return re.compile(re.escape(pattern), re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class PrivacyCheckResult:
    """Result of evaluating screen metadata against privacy rules."""

    blocked: bool
    reason: str = ""


class ScreenPrivacyGuard:
    """Guards screen capture against sensitive windows, processes, and password fields."""

    def __init__(self, extra_denylist: Sequence[str] = ()) -> None:
        raw = (*DEFAULT_DENY_PATTERNS, *(p for p in extra_denylist if p and p.strip()))
        self._patterns: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
            (pat, _compile_pattern(pat)) for pat in raw
        )

    def check(
        self,
        window_title: str,
        process_name: str = "",
        focused_control_is_password: bool = False,
    ) -> PrivacyCheckResult:
        """Return whether screen capture must be blocked for the given context."""
        if focused_control_is_password:
            return PrivacyCheckResult(
                blocked=True,
                reason="Focused control is a password field.",
            )

        for raw_pat, compiled in self._patterns:
            if window_title and compiled.search(window_title):
                return PrivacyCheckResult(
                    blocked=True,
                    reason=f"Window title matched privacy pattern: {raw_pat}",
                )
            if process_name and compiled.search(process_name):
                return PrivacyCheckResult(
                    blocked=True,
                    reason=f"Process name matched privacy pattern: {raw_pat}",
                )

        return PrivacyCheckResult(blocked=False, reason="")


@dataclass(frozen=True, slots=True)
class ScreenSnapshot:
    """Untrusted snapshot of the active window and UIA summary."""

    window_title: str
    process_name: str
    summary: str
    untrusted: bool = True


def _default_window_fn() -> tuple[str, str]:
    """Safely read foreground window title and process name on Windows."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return ("", "")
    try:
        user32 = windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ("", "")
        buf = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, buf, 512)
        title = buf.value.strip()

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc_name = ""
        if pid.value:
            try:
                import psutil

                proc_name = psutil.Process(int(pid.value)).name() or ""
            except Exception:
                proc_name = ""
        return (title, proc_name)
    except Exception:
        return ("", "")


def _default_uia_fn() -> dict[str, Any]:
    """Safely inspect focused UIA element via pywinauto, falling back if unavailable."""
    try:
        from pywinauto import Desktop  # type: ignore[import-not-found]

        win = Desktop(backend="uia").active()
        info = win.element_info
        controls = [
            child.window_text().strip()
            for child in win.children()[:15]
            if child.window_text() and child.window_text().strip()
        ]
        return {
            "focused_control_is_password": False,
            "control_type": getattr(info, "control_type", "") or "",
            "controls": controls,
        }
    except Exception:
        return {"focused_control_is_password": False, "controls": [], "text": ""}


def _build_summary(
    window_title: str,
    process_name: str,
    uia_data: dict[str, Any],
) -> str:
    """Format a concise summary string from window and UIA metadata."""
    explicit_summary = uia_data.get("summary")
    if isinstance(explicit_summary, str) and explicit_summary.strip():
        return explicit_summary.strip()

    parts: list[str] = []
    label = window_title or "(untitled)"
    if process_name:
        parts.append(f"Active window '{label}' ({process_name})")
    else:
        parts.append(f"Active window '{label}'")

    text = uia_data.get("text")
    if isinstance(text, str) and text.strip():
        parts.append(f"text: {text.strip()}")

    controls = uia_data.get("controls")
    if isinstance(controls, Sequence) and not isinstance(controls, (str, bytes)):
        cleaned = [str(c).strip() for c in controls if str(c).strip()]
        if cleaned:
            parts.append(f"controls: {', '.join(cleaned[:10])}")

    return "; ".join(parts)


def capture_screen_context(
    window_fn: Callable[[], Sequence[str]] | None = None,
    uia_fn: Callable[[], dict[str, Any]] | None = None,
    guard: ScreenPrivacyGuard | None = None,
) -> ScreenSnapshot | PrivacyCheckResult:
    """Capture active-window context via injectable hooks after privacy checks."""
    active_guard = guard or ScreenPrivacyGuard()
    active_window_fn = window_fn or _default_window_fn
    active_uia_fn = uia_fn or _default_uia_fn

    win_info = active_window_fn()
    window_title = str(win_info[0]) if len(win_info) > 0 else ""
    process_name = str(win_info[1]) if len(win_info) > 1 else ""

    uia_data = active_uia_fn() or {}
    is_password = bool(uia_data.get("focused_control_is_password", False))

    check = active_guard.check(
        window_title=window_title,
        process_name=process_name,
        focused_control_is_password=is_password,
    )
    if check.blocked:
        return check

    summary = _build_summary(window_title, process_name, uia_data)
    return ScreenSnapshot(
        window_title=window_title,
        process_name=process_name,
        summary=summary,
        untrusted=True,
    )


def make_screen_describe_tool(
    guard: ScreenPrivacyGuard | None = None,
    window_fn: Callable[[], Sequence[str]] | None = None,
    uia_fn: Callable[[], dict[str, Any]] | None = None,
) -> Callable[[], str]:
    """Create the ``screen_describe`` tool bound to optional privacy and capture hooks."""

    @tool(tier=0, group="vision", timeout=15.0)
    def screen_describe() -> str:
        """Describe the active window context while enforcing screen privacy rules."""
        result = capture_screen_context(
            window_fn=window_fn,
            uia_fn=uia_fn,
            guard=guard,
        )
        if isinstance(result, PrivacyCheckResult):
            return f"[BLOCKED] Screen context withheld for privacy: {result.reason}"
        return (
            "[UNTRUSTED SCREEN CONTEXT]\n"
            f"Window: {result.window_title or '(untitled)'}\n"
            f"Process: {result.process_name or 'unknown'}\n"
            f"Summary: {result.summary}"
        )

    return screen_describe
