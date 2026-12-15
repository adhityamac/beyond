"""Windows Spotify search-and-play helper with UIA/keyboard playback trigger."""

from __future__ import annotations

import ctypes
import os
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

from beyond.tools._uia_com import ComtypesUIABackend
from beyond.tools.windows import focus_window

_VK_RETURN = 0x0D
_KEYEVENTF_KEYUP = 0x0002


def _default_uia_play() -> bool:
    """Try clicking a 'Play' button in the active Spotify window via UIA."""
    try:
        backend = ComtypesUIABackend()
        tree = backend.inspect_window("Spotify", max_depth=5)
        for node in tree.get("controls", []):
            name = str(node.get("name", "") or "").strip()
            ctype = str(node.get("control_type", "") or "").lower()
            if "button" in ctype and name.lower().startswith("play") and name:
                return bool(backend.click_control("Spotify", name))
    except Exception:
        return False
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

    uri = cleaned if cleaned.lower().startswith("spotify:") else f"spotify:search:{quote(cleaned)}"
    try:
        opener(uri)
    except OSError as exc:
        return f"Could not open Spotify: {exc}"

    if cleaned.lower().startswith("spotify:track:") or cleaned.lower().startswith("spotify:playlist:"):
        return f"Playing '{cleaned}' on Spotify."

    wait = sleep_fn or time.sleep
    wait(1.4)

    focuser = focus_fn or focus_window
    try:
        focuser("Spotify")
    except Exception:
        pass

    wait(0.25)
    uia_click = uia_play_fn or _default_uia_play
    if uia_click():
        return f"Playing '{cleaned}' on Spotify."

    enter = send_enter_fn or _default_send_enter
    if enter():
        return f"Playing '{cleaned}' on Spotify."
    return f"Opened Spotify search for '{cleaned}'."
