"""Windows clipboard read/write tools using Win32 ctypes."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Any

from beyond.tools.meta import tool

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

_configured_libs: set[int] = set()


def _configure_win32_types(user32: Any, kernel32: Any) -> None:
    """Ensure 64-bit safe argtypes/restype on real ctypes WinDLL instances."""
    win_dll_type = getattr(ctypes, "WinDLL", None)
    if win_dll_type is None:
        return

    if isinstance(user32, win_dll_type) and id(user32) not in _configured_libs:
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = wintypes.BOOL
        user32.EmptyClipboard.argtypes = []
        user32.EmptyClipboard.restype = wintypes.BOOL
        user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
        user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
        user32.GetClipboardData.argtypes = [wintypes.UINT]
        user32.GetClipboardData.restype = wintypes.HANDLE
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.SetClipboardData.restype = wintypes.HANDLE
        _configured_libs.add(id(user32))

    if isinstance(kernel32, win_dll_type) and id(kernel32) not in _configured_libs:
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.restype = wintypes.HGLOBAL
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = wintypes.LPVOID
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        _configured_libs.add(id(kernel32))


def _get_win32_libs() -> tuple[Any, Any]:
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise RuntimeError("Windows clipboard is only supported on Windows.")
    user32 = windll.user32
    kernel32 = windll.kernel32
    _configure_win32_types(user32, kernel32)
    return user32, kernel32


@tool(tier=0, group="clipboard", timeout=5.0)
def clipboard_read() -> str:
    """Read plain Unicode text from the Windows clipboard."""
    try:
        user32, kernel32 = _get_win32_libs()
    except RuntimeError as exc:
        return str(exc)

    try:
        if not user32.OpenClipboard(None):
            return "Clipboard is currently locked by another application."
    except OSError as exc:
        return f"Could not open clipboard: {exc}"

    try:
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return "Clipboard is empty or does not contain text."

        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return "Clipboard is empty."

        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return "Could not lock clipboard memory."

        try:
            text = ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)

        if not text:
            return "Clipboard is empty."
        return text
    except OSError as exc:
        return f"Could not read clipboard: {exc}"
    finally:
        user32.CloseClipboard()


@tool(tier=1, group="clipboard", timeout=5.0)
def clipboard_write(text: str) -> str:
    """Write plain Unicode text to the Windows clipboard.

    Args:
        text: Text string to copy to the clipboard.
    """
    if text is None:
        return "Cannot copy empty value to clipboard."
    value = str(text)

    try:
        user32, kernel32 = _get_win32_libs()
    except RuntimeError as exc:
        return str(exc)

    raw_bytes = value.encode("utf-16-le") + b"\x00\x00"
    hglobal = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(raw_bytes))
    if not hglobal:
        return "Failed to allocate clipboard memory."

    ptr = kernel32.GlobalLock(hglobal)
    if not ptr:
        kernel32.GlobalFree(hglobal)
        return "Failed to lock clipboard memory."

    try:
        ctypes.memmove(ptr, raw_bytes, len(raw_bytes))
    finally:
        kernel32.GlobalUnlock(hglobal)

    try:
        if not user32.OpenClipboard(None):
            kernel32.GlobalFree(hglobal)
            return "Clipboard is currently locked by another application."
    except OSError as exc:
        kernel32.GlobalFree(hglobal)
        return f"Could not open clipboard: {exc}"

    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(CF_UNICODETEXT, hglobal):
            kernel32.GlobalFree(hglobal)
            return "Failed to write text to clipboard."
    except OSError as exc:
        kernel32.GlobalFree(hglobal)
        return f"Failed to write text to clipboard: {exc}"
    finally:
        user32.CloseClipboard()

    return f"Copied {len(value)} characters to clipboard."
