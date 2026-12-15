"""Windows Spotify search-and-play helper with UIA and Win32 playback triggers."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from beyond.tools._uia_com import ComtypesUIABackend
from beyond.tools.apps import _find_windows_app
from beyond.tools.windows import focus_window

_VK_RETURN = 0x0D
_KEYEVENTF_KEYUP = 0x0002
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004


def _is_spotify_running() -> bool:
    """Return True if a Spotify window is currently open."""
    try:
        backend = ComtypesUIABackend()
        backend._resolve_window("Spotify")
        return True
    except Exception:
        return False


def _launch_spotify_accessible(sleep_fn: Callable[[float], None]) -> None:
    """Launch Spotify.exe with renderer accessibility enabled if installed."""
    exe = _find_windows_app("spotify")
    if isinstance(exe, Path) and exe.is_file():
        subprocess.Popen([str(exe), "--force-renderer-accessibility"], shell=False)
        sleep_fn(2.2)


def _default_uia_play() -> bool:
    """Try clicking a 'Play' button in the active Spotify window via UIA."""
    try:
        backend = ComtypesUIABackend()
        _, controls = backend.inspect_window("Spotify", max_depth=10, max_controls=200)
        for node in controls:
            name = str(getattr(node, "name", "") or "").strip()
            ctype = str(getattr(node, "control_type", "") or "").lower()
            if "button" in ctype and name.lower().startswith("play") and name:
                backend.click_control("Spotify", name)
                return True
    except Exception:
        return False
    return False


def _default_click_first_song() -> bool:
    """Double-click the first song row in Spotify's search results as a Win32 fallback."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return False
    try:
        backend = ComtypesUIABackend()
        hwnd, _, _, _ = backend._resolve_window("Spotify")
        rect = ctypes.wintypes.RECT()
        if not windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return False
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width < 400 or height < 300:
            return False
        x = rect.left + int(width * 0.58)
        y = rect.top + 215
        windll.user32.SetCursorPos(x, y)
        for _ in range(2):
            windll.user32.mouse_event(_MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            windll.user32.mouse_event(_MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            time.sleep(0.05)
        return True
    except Exception:
        return False


def _default_send_enter() -> bool:
    """Send an Enter keystroke to the foreground window on Windows."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return False
    try:
        windll.user32.keybd_event(_VK_RETURN, 0, 0, 0)
        windll.user32.keybd_event(_VK_RETURN, 0, _KEYEVENTF_KEYUP, 0)
        return True
    except OSError:
        return False


def play_spotify_query(
    query: str,
    *,
    startfile_fn: Callable[[str], Any] | None = None,
    focus_fn: Callable[[str], str] | None = None,
    uia_play_fn: Callable[[], bool] | None = None,
    click_fallback_fn: Callable[[], bool] | None = None,
    send_enter_fn: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> str:
    """Open Spotify for ``query`` and trigger playback of the matching result."""
    cleaned = (query or "").strip()
    if not cleaned:
        return "Please specify a song, artist, or playlist to play on Spotify."

    opener = startfile_fn or getattr(os, "startfile", None)
    if opener is None:
        return "Spotify URI launch is only supported on Windows."

    wait = sleep_fn or time.sleep
    if startfile_fn is None and not _is_spotify_running():
        _launch_spotify_accessible(wait)

    uri = cleaned if cleaned.lower().startswith("spotify:") else f"spotify:search:{quote(cleaned)}"
    try:
        opener(uri)
    except OSError as exc:
        return f"Could not open Spotify: {exc}"

    if cleaned.lower().startswith("spotify:track:") or cleaned.lower().startswith("spotify:playlist:"):
        return f"Playing '{cleaned}' on Spotify."

    wait(1.6)
    focuser = focus_fn or focus_window
    try:
        focuser("Spotify")
    except Exception:
        pass

    wait(0.3)
    uia_click = uia_play_fn or _default_uia_play
    if uia_click():
        return f"Playing '{cleaned}' on Spotify."

    click_song = click_fallback_fn or _default_click_first_song
    if click_song():
        return f"Playing '{cleaned}' on Spotify."

    enter = send_enter_fn or _default_send_enter
    if enter():
        return f"Playing '{cleaned}' on Spotify."
    return f"Opened Spotify search for '{cleaned}'."
