"""Unit tests for beyond.tools.windows."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from beyond.tools import windows as win_mod


def _fake_user32(
    *,
    windows: list[tuple[int, str, bool]] | None = None,
    iconic: bool = False,
    work_area: tuple[int, int, int, int] = (0, 0, 1920, 1040),
) -> MagicMock:
    """Build a mock user32 DLL with realistic EnumWindows and GetMonitorInfoW behavior."""
    win_list = windows or []
    user32 = MagicMock()
    user32.IsIconic.return_value = 1 if iconic else 0
    user32.SetForegroundWindow.return_value = 1
    user32.ShowWindow.return_value = 1
    user32.SetWindowPos.return_value = 1
    user32.PostMessageW.return_value = 1
    user32.MonitorFromWindow.return_value = 999

    def enum_windows(cb, _lparam):
        for hwnd, _title, _vis in win_list:
            cb(hwnd, 0)
        return 1

    def is_visible(hwnd):
        for h, _t, vis in win_list:
            if h == hwnd:
                return 1 if vis else 0
        return 0

    def get_len(hwnd):
        for h, title, _vis in win_list:
            if h == hwnd:
                return len(title)
        return 0

    def get_text(hwnd, buf, max_len):
        for h, title, _vis in win_list:
            if h == hwnd:
                buf.value = title[: max_len - 1]
                return len(buf.value)
        return 0

    def get_monitor_info(_hmon, mi_ptr):
        mi = ctypes.cast(mi_ptr, ctypes.POINTER(win_mod.MONITORINFO)).contents
        mi.rcWork.left, mi.rcWork.top, mi.rcWork.right, mi.rcWork.bottom = work_area
        return 1

    user32.EnumWindows.side_effect = enum_windows
    user32.IsWindowVisible.side_effect = is_visible
    user32.GetWindowTextLengthW.side_effect = get_len
    user32.GetWindowTextW.side_effect = get_text
    user32.GetMonitorInfoW.side_effect = get_monitor_info
    return user32


def test_list_windows_filters_invisible_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    user32 = _fake_user32(
        windows=[
            (101, "Visual Studio Code", True),
            (102, "", True),
            (103, "Hidden Helper", False),
            (104, "Spotify", True),
        ]
    )
    monkeypatch.setattr(win_mod, "_get_user32", lambda: user32)

    out = win_mod.list_windows()
    assert "Visual Studio Code" in out
    assert "Spotify" in out
    assert "Hidden Helper" not in out


def test_list_windows_empty_and_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(win_mod, "_enumerate_windows", lambda: [])
    assert win_mod.list_windows() == "No open windows found."

    monkeypatch.setattr(
        win_mod,
        "_enumerate_windows",
        MagicMock(side_effect=RuntimeError("Windows only")),
    )
    assert "Could not list windows" in win_mod.list_windows()


def test_focus_window_restores_minimized_and_focuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user32 = _fake_user32(
        windows=[(201, "Notepad - notes.txt", True), (202, "Notepad", True)],
        iconic=True,
    )
    monkeypatch.setattr(win_mod, "_get_user32", lambda: user32)

    # Exact match wins over earlier substring match
    res = win_mod.focus_window("notepad")
    assert res == "Focused 'Notepad'."
    user32.IsIconic.assert_called_once_with(202)
    user32.ShowWindow.assert_called_once_with(202, win_mod.SW_RESTORE)
    user32.SetForegroundWindow.assert_called_once_with(202)

    # Non-iconic skips ShowWindow
    user32.reset_mock()
    user32.IsIconic.return_value = 0
    res2 = win_mod.focus_window("notes")
    assert res2 == "Focused 'Notepad - notes.txt'."
    user32.ShowWindow.assert_not_called()
    user32.SetForegroundWindow.assert_called_once_with(201)


def test_focus_window_missing_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(win_mod, "_enumerate_windows", lambda: [(1, "Chrome")])
    assert "specify a window" in win_mod.focus_window("  ").lower()
    assert "No open window matching 'Firefox'" in win_mod.focus_window("Firefox")


def test_snap_window_work_area_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    user32 = _fake_user32(
        windows=[(301, "Chrome", True)],
        iconic=False,
        work_area=(100, 40, 2020, 1080),  # 1920 x 1040
    )
    monkeypatch.setattr(win_mod, "_get_user32", lambda: user32)

    assert win_mod.snap_window("chrome", "left") == "Snapped 'Chrome' to left."
    user32.SetWindowPos.assert_called_with(301, 0, 100, 40, 960, 1040, win_mod.SWP_NOZORDER)

    assert win_mod.snap_window("chrome", "right") == "Snapped 'Chrome' to right."
    user32.SetWindowPos.assert_called_with(301, 0, 1060, 40, 960, 1040, win_mod.SWP_NOZORDER)

    assert win_mod.snap_window("chrome", "top") == "Snapped 'Chrome' to top."
    user32.SetWindowPos.assert_called_with(301, 0, 100, 40, 1920, 520, win_mod.SWP_NOZORDER)

    assert win_mod.snap_window("chrome", "bottom") == "Snapped 'Chrome' to bottom."
    user32.SetWindowPos.assert_called_with(301, 0, 100, 560, 1920, 520, win_mod.SWP_NOZORDER)


def test_snap_window_state_actions_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user32 = _fake_user32(windows=[(401, "Code", True)], iconic=True)
    monkeypatch.setattr(win_mod, "_get_user32", lambda: user32)

    assert win_mod.snap_window("code", "maximize") == "Snapped 'Code' to maximize."
    user32.ShowWindow.assert_called_with(401, win_mod.SW_MAXIMIZE)

    assert win_mod.snap_window("code", "minimize") == "Snapped 'Code' to minimize."
    user32.ShowWindow.assert_called_with(401, win_mod.SW_MINIMIZE)

    assert win_mod.snap_window("code", "restore") == "Snapped 'Code' to restore."
    user32.ShowWindow.assert_called_with(401, win_mod.SW_RESTORE)

    bad = win_mod.snap_window("code", "diagonal")
    assert "Unknown snap position" in bad


def test_close_window_requires_confirmation_and_posts_wm_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user32 = _fake_user32(windows=[(501, "Untitled - Notepad", True)])
    monkeypatch.setattr(win_mod, "_get_user32", lambda: user32)

    refused = win_mod.close_window("notepad")
    assert "confirm" in refused.lower()
    user32.PostMessageW.assert_not_called()

    closed = win_mod.close_window("notepad", confirm=True)
    assert closed == "Closed 'Untitled - Notepad'."
    user32.PostMessageW.assert_called_once_with(501, win_mod.WM_CLOSE, 0, 0)

    assert "specify a window" in win_mod.close_window("", confirm=True).lower()
