"""Windows window management tools using pure Win32 ctypes (user32)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Any

from beyond.tools.meta import tool

SW_MAXIMIZE = 3
SW_MINIMIZE = 6
SW_RESTORE = 9
WM_CLOSE = 0x0010
MONITOR_DEFAULTTONEAREST = 2
SWP_NOZORDER = 0x0004

VALID_SNAP_POSITIONS = frozenset(
    {"left", "right", "top", "bottom", "maximize", "minimize", "restore"}
)

_configured_libs: set[int] = set()


class MONITORINFO(ctypes.Structure):
    """Win32 MONITORINFO structure for GetMonitorInfoW."""

    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def _configure_user32(user32: Any) -> None:
    """Ensure 64-bit safe argtypes/restype on real ctypes WinDLL user32 instances."""
    win_dll_type = getattr(ctypes, "WinDLL", None)
    if win_dll_type is None or not isinstance(user32, win_dll_type):
        return
    if id(user32) in _configured_libs:
        return

    wnd_enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [wnd_enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.PostMessageW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.PostMessageW.restype = wintypes.BOOL

    _configured_libs.add(id(user32))


def _get_user32() -> Any:
    """Return configured ctypes.windll.user32 or raise RuntimeError off Windows."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise RuntimeError("Window management is only supported on Windows.")
    user32 = windll.user32
    _configure_user32(user32)
    return user32


def _enumerate_windows() -> list[tuple[int, str]]:
    """Return ``[(hwnd, title), ...]`` for visible top-level windows with titles."""
    user32 = _get_user32()
    results: list[tuple[int, str]] = []
    wnd_enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title:
            results.append((int(hwnd), title))
        return True

    cb = wnd_enum_proc(_callback)
    user32.EnumWindows(cb, 0)
    return results


def _get_work_area(hwnd: int) -> tuple[int, int, int, int]:
    """Return ``(left, top, right, bottom)`` work-area coordinates for ``hwnd``."""
    user32 = _get_user32()
    hmon = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
    if not hmon:
        raise OSError("Could not determine monitor for window.")
    mi = MONITORINFO()
    mi.cbSize = ctypes.sizeof(MONITORINFO)
    if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
        raise OSError("GetMonitorInfoW failed.")
    rc = mi.rcWork
    return int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)


def _focus_hwnd(hwnd: int) -> bool:
    """Restore ``hwnd`` if minimized and bring it to the foreground."""
    user32 = _get_user32()
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    return bool(user32.SetForegroundWindow(hwnd))


def _snap_hwnd(hwnd: int, position: str) -> None:
    """Apply snap/state positioning to ``hwnd``."""
    user32 = _get_user32()
    if position == "maximize":
        user32.ShowWindow(hwnd, SW_MAXIMIZE)
        return
    if position == "minimize":
        user32.ShowWindow(hwnd, SW_MINIMIZE)
        return
    if position == "restore":
        user32.ShowWindow(hwnd, SW_RESTORE)
        return

    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)

    left, top, right, bottom = _get_work_area(hwnd)
    width = right - left
    height = bottom - top
    half_w = width // 2
    half_h = height // 2

    if position == "left":
        x, y, w, h = left, top, half_w, height
    elif position == "right":
        x, y, w, h = left + half_w, top, width - half_w, height
    elif position == "top":
        x, y, w, h = left, top, width, half_h
    elif position == "bottom":
        x, y, w, h = left, top + half_h, width, height - half_h
    else:
        raise ValueError(f"Unsupported snap position: {position}")

    if not user32.SetWindowPos(hwnd, 0, x, y, w, h, SWP_NOZORDER):
        raise OSError("SetWindowPos failed.")


def _close_hwnd(hwnd: int) -> bool:
    """Send ``WM_CLOSE`` to ``hwnd``."""
    user32 = _get_user32()
    return bool(user32.PostMessageW(hwnd, WM_CLOSE, 0, 0))


def _find_window(query: str) -> tuple[int, str] | None:
    """Find the best matching visible window for ``query`` (exact then substring)."""
    needle = (query or "").strip().lower()
    if not needle:
        return None
    windows = _enumerate_windows()
    for hwnd, title in windows:
        if title.lower() == needle:
            return hwnd, title
    for hwnd, title in windows:
        if needle in title.lower():
            return hwnd, title
    return None


@tool(tier=0, group="windows", timeout=10.0)
def list_windows() -> str:
    """List visible top-level windows with non-empty titles."""
    try:
        windows = _enumerate_windows()
    except (RuntimeError, OSError) as exc:
        return f"Could not list windows: {exc}"

    if not windows:
        return "No open windows found."
    return "Open windows: " + "; ".join(title for _, title in windows) + "."


@tool(tier=1, group="windows", timeout=10.0)
def focus_window(query: str) -> str:
    """Restore if minimized and focus the first window matching ``query``.

    Args:
        query: Case-insensitive window title or substring to match.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return "Please specify a window title to focus."

    try:
        match = _find_window(cleaned)
        if match is None:
            return f"No open window matching '{cleaned}'."
        hwnd, title = match
        if not _focus_hwnd(hwnd):
            return f"Found '{title}', but Windows refused to focus it."
    except (RuntimeError, OSError) as exc:
        return f"Could not focus window: {exc}"

    return f"Focused '{title}'."


@tool(tier=1, group="windows", timeout=10.0)
def snap_window(query: str, position: str) -> str:
    """Snap or resize a matching window on its current monitor.

    Args:
        query: Case-insensitive window title or substring to match.
        position: Target placement: left, right, top, bottom, maximize, minimize, or restore.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return "Please specify a window title to snap."

    pos = (position or "").strip().lower()
    if pos not in VALID_SNAP_POSITIONS:
        valid = ", ".join(sorted(VALID_SNAP_POSITIONS))
        return f"Unknown snap position '{position}'. Valid positions: {valid}."

    try:
        match = _find_window(cleaned)
        if match is None:
            return f"No open window matching '{cleaned}'."
        hwnd, title = match
        _snap_hwnd(hwnd, pos)
    except (RuntimeError, OSError, ValueError) as exc:
        return f"Could not snap window: {exc}"

    return f"Snapped '{title}' to {pos}."


@tool(tier=2, group="windows", timeout=10.0)
def close_window(query: str, confirm: bool = False) -> str:
    """Close a matching window after explicit confirmation.

    Args:
        query: Case-insensitive window title or substring to match.
        confirm: Must be True to actually send WM_CLOSE.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return "Please specify a window title to close."

    if not confirm:
        return (
            f"Confirmation required to close window matching '{cleaned}'. "
            "Call close_window with confirm=True to proceed."
        )

    try:
        match = _find_window(cleaned)
        if match is None:
            return f"No open window matching '{cleaned}'."
        hwnd, title = match
        if not _close_hwnd(hwnd):
            return f"Failed to send close request to '{title}'."
    except (RuntimeError, OSError) as exc:
        return f"Could not close window: {exc}"

    return f"Closed '{title}'."
