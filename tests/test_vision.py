"""Unit tests for beyond.tools.vision."""

from __future__ import annotations

import builtins
import ctypes
from ctypes import wintypes
import io
from types import SimpleNamespace
from unittest.mock import MagicMock

import ollama
from PIL import Image
import psutil
import pytest

from beyond.tools import vision as vision_mod


def _fake_user32(
    *,
    hwnd: int = 4242,
    title: str = "Visual Studio Code",
    pid: int = 9001,
    rect: tuple[int, int, int, int] = (100, 50, 1380, 770),
    rect_ok: int = 1,
) -> MagicMock:
    """Build a mock Win32 user32 DLL for active-window tests."""
    user32 = MagicMock()
    user32.GetForegroundWindow.return_value = hwnd

    def get_text(_hwnd, buf, max_len):
        buf.value = title[: max_len - 1]
        return len(buf.value)

    def get_pid(_hwnd, pid_ptr):
        pid_out = ctypes.cast(pid_ptr, ctypes.POINTER(wintypes.DWORD)).contents
        pid_out.value = pid
        return 1

    def get_rect(_hwnd, rect_ptr):
        r = ctypes.cast(rect_ptr, ctypes.POINTER(wintypes.RECT)).contents
        r.left, r.top, r.right, r.bottom = rect
        return rect_ok

    user32.GetWindowTextW.side_effect = get_text
    user32.GetWindowThreadProcessId.side_effect = get_pid
    user32.GetWindowRect.side_effect = get_rect
    return user32


def test_get_active_window_returns_title_process_and_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user32 = _fake_user32(
        hwnd=101,
        title="main.py - beyond",
        pid=4321,
        rect=(10, 20, 1290, 740),
    )
    monkeypatch.setattr(vision_mod, "_get_user32", lambda: user32)
    monkeypatch.setattr(
        vision_mod.psutil,
        "Process",
        lambda pid: SimpleNamespace(name=lambda: "Code.exe") if pid == 4321 else None,
    )

    out = vision_mod.get_active_window()
    assert "main.py - beyond" in out
    assert "Code.exe" in out
    assert "1280x720" in out
    assert "(10, 20, 1290, 740)" in out


def test_get_active_window_fallbacks_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Empty title and psutil failure fall back cleanly
    user32 = _fake_user32(hwnd=55, title="", pid=777, rect=(0, 0, 800, 600))
    monkeypatch.setattr(vision_mod, "_get_user32", lambda: user32)

    def raise_no_proc(_pid: int):
        raise psutil.NoSuchProcess(777)

    monkeypatch.setattr(vision_mod.psutil, "Process", raise_no_proc)
    out = vision_mod.get_active_window()
    assert "(untitled)" in out
    assert "unknown" in out
    assert "800x600" in out

    # No foreground window
    monkeypatch.setattr(vision_mod, "_get_user32", lambda: _fake_user32(hwnd=0))
    assert "No active foreground window" in vision_mod.get_active_window()

    # Non-Windows / RuntimeError
    monkeypatch.setattr(
        vision_mod,
        "_get_user32",
        MagicMock(side_effect=RuntimeError("Windows only")),
    )
    assert "Could not inspect active window" in vision_mod.get_active_window()


def test_capture_screen_png_active_and_full_in_memory_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        vision_mod,
        "_get_active_window_info",
        lambda: ("Editor", "Code.exe", (10, 20, 110, 120)),
    )

    grab_calls: list[tuple[int, int, int, int] | None] = []
    real_img = Image.new("RGB", (8, 8), color=(12, 34, 56))
    save_targets: list[object] = []
    orig_save = real_img.save

    def spy_save(fp, format=None, **kwargs):
        save_targets.append(fp)
        return orig_save(fp, format=format, **kwargs)

    monkeypatch.setattr(real_img, "save", spy_save)

    def fake_grab(bbox=None):
        grab_calls.append(bbox)
        return real_img

    monkeypatch.setattr(vision_mod.ImageGrab, "grab", fake_grab)

    open_calls: list[object] = []
    orig_open = builtins.open

    def spy_open(*args, **kwargs):
        open_calls.append((args, kwargs))
        return orig_open(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)

    active_png = vision_mod.capture_screen_png("active")
    full_png = vision_mod.capture_screen_png("full")

    assert active_png.startswith(b"\x89PNG\r\n\x1a\n")
    assert full_png.startswith(b"\x89PNG\r\n\x1a\n")
    assert grab_calls == [(10, 20, 110, 120), None]
    assert len(save_targets) == 2
    assert all(isinstance(target, io.BytesIO) for target in save_targets)
    assert open_calls == []


def test_capture_screen_png_rejects_invalid_target_and_empty_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="Invalid capture target"):
        vision_mod.capture_screen_png("monitor-2")

    with pytest.raises(ValueError, match="Invalid capture target"):
        vision_mod.capture_screen_png("")

    monkeypatch.setattr(
        vision_mod,
        "_get_active_window_info",
        lambda: ("Zero", "app.exe", (100, 100, 100, 200)),
    )
    with pytest.raises(RuntimeError, match="empty or invalid bounds"):
        vision_mod.capture_screen_png("active")


def test_make_vision_tools_inspect_screen_sends_multimodal_payload() -> None:
    captured_targets: list[str] = []
    fake_png = b"\x89PNG\r\n\x1a\nfake"

    def fake_capture(target: str) -> bytes:
        captured_targets.append(target)
        return fake_png

    chat_calls: list[dict[str, object]] = []

    def fake_chat(**kwargs):
        chat_calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content="A terminal window is open."))

    get_win, inspect_screen = vision_mod.make_vision_tools(
        model="qwen3-vl:8b",
        chat_fn=fake_chat,
        capture_fn=fake_capture,
    )

    assert get_win is vision_mod.get_active_window
    answer = inspect_screen("What error is shown?", "full")

    assert answer == "A terminal window is open."
    assert captured_targets == ["full"]
    assert chat_calls == [
        {
            "model": "qwen3-vl:8b",
            "messages": [
                {
                    "role": "user",
                    "content": "What error is shown?",
                    "images": [fake_png],
                }
            ],
            "think": False,
        }
    ]


def test_inspect_screen_retries_without_think_on_response_error() -> None:
    calls: list[dict[str, object]] = []

    def fake_chat(**kwargs):
        calls.append(dict(kwargs))
        if "think" in kwargs:
            raise ollama.ResponseError("unknown field 'think'")
        return {"message": {"content": "Desktop with browser open."}}

    _get_win, inspect_screen = vision_mod.make_vision_tools(
        model="llava:7b",
        chat_fn=fake_chat,
        capture_fn=lambda _target: b"png-bytes",
    )

    result = inspect_screen()
    assert result == "Desktop with browser open."
    assert len(calls) == 2
    assert calls[0]["think"] is False
    assert "think" not in calls[1]
    assert calls[1]["messages"][0]["images"] == [b"png-bytes"]


def test_inspect_screen_handles_capture_and_non_think_chat_errors() -> None:
    def bad_capture(target: str) -> bytes:
        raise ValueError(f"Invalid capture target {target!r}")

    _get_win, inspect_bad_target = vision_mod.make_vision_tools(
        model="qwen3-vl:8b",
        chat_fn=MagicMock(),
        capture_fn=bad_capture,
    )
    assert "Could not capture screen" in inspect_bad_target("Describe", "bogus")

    def bad_chat(**_kwargs):
        raise ollama.ResponseError("model not found", status_code=404)

    _get_win2, inspect_bad_chat = vision_mod.make_vision_tools(
        model="missing-model",
        chat_fn=bad_chat,
        capture_fn=lambda _t: b"png",
    )
    out = inspect_bad_chat("Describe", "active")
    assert "Could not inspect screen" in out
    assert "model not found" in out
