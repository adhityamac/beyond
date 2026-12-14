"""On-demand vision and active-window inspection tools."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import io
from typing import Any, Callable

import ollama
from PIL import ImageGrab
import psutil

from beyond.tools.meta import tool

VALID_CAPTURE_TARGETS = frozenset({"active", "full"})

_configured_libs: set[int] = set()


def _configure_user32(user32: Any) -> None:
    """Ensure 64-bit safe argtypes/restype on real ctypes WinDLL user32 instances."""
    win_dll_type = getattr(ctypes, "WinDLL", None)
    if win_dll_type is None or not isinstance(user32, win_dll_type):
        return
    if id(user32) in _configured_libs:
        return

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL

    _configured_libs.add(id(user32))


def _get_user32() -> Any:
    """Return configured ctypes.windll.user32 or raise RuntimeError off Windows."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise RuntimeError("Active window inspection is only supported on Windows.")
    user32 = windll.user32
    _configure_user32(user32)
    return user32


def _get_process_name(pid: int) -> str:
    """Return the executable name for ``pid``, or ``'unknown'`` on failure."""
    if pid <= 0:
        return "unknown"
    try:
        return psutil.Process(pid).name() or "unknown"
    except (psutil.Error, OSError):
        return "unknown"


def _get_active_window_info() -> tuple[str, str, tuple[int, int, int, int]]:
    """Return ``(title, process_name, (left, top, right, bottom))`` for the foreground window."""
    user32 = _get_user32()
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        raise RuntimeError("No active foreground window.")

    buf = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, buf, 512)
    title = buf.value.strip() or "(untitled)"

    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    process_name = _get_process_name(int(pid.value))

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("Could not read active window bounds.")

    bounds = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    return title, process_name, bounds


@tool(tier=0, group="vision", timeout=10.0)
def get_active_window() -> str:
    """Return the title, process name, and dimensions of the active foreground window."""
    try:
        title, process_name, (left, top, right, bottom) = _get_active_window_info()
    except (RuntimeError, OSError) as exc:
        return f"Could not inspect active window: {exc}"

    width = max(0, right - left)
    height = max(0, bottom - top)
    return (
        f"Active window: '{title}' "
        f"(process: {process_name}, size: {width}x{height}, "
        f"bounds: ({left}, {top}, {right}, {bottom}))"
    )


def capture_screen_png(target: str = "active") -> bytes:
    """Capture the active window or full screen as in-memory PNG bytes.

    Args:
        target: Capture scope, either ``"active"`` or ``"full"``.

    Returns:
        Raw PNG-encoded image bytes.
    """
    normalized = (target or "").strip().lower()
    if normalized not in VALID_CAPTURE_TARGETS:
        valid = ", ".join(sorted(VALID_CAPTURE_TARGETS))
        raise ValueError(
            f"Invalid capture target {target!r}. Expected one of: {valid}."
        )

    bbox: tuple[int, int, int, int] | None = None
    if normalized == "active":
        _title, _proc, (left, top, right, bottom) = _get_active_window_info()
        if right <= left or bottom <= top:
            raise RuntimeError("Active window has empty or invalid bounds.")
        bbox = (left, top, right, bottom)

    image = ImageGrab.grab(bbox=bbox)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _extract_response_text(response: Any) -> str:
    """Extract text content from an Ollama chat response object or dict."""
    if isinstance(response, str):
        return response.strip()
    if isinstance(response, dict):
        message = response.get("message") or {}
        if isinstance(message, dict):
            return str(message.get("content") or "").strip()
        return str(getattr(message, "content", "") or "").strip()
    message = getattr(response, "message", None)
    if message is not None:
        return str(getattr(message, "content", "") or "").strip()
    return str(response or "").strip()


def make_vision_tools(
    model: str,
    chat_fn: Callable[..., Any] | None = None,
    capture_fn: Callable[[str], bytes] | None = None,
) -> tuple[Callable[[], str], Callable[[str, str], str]]:
    """Create on-demand vision tool callables bound to an Ollama vision model.

    Args:
        model: Ollama model name capable of multimodal image input.
        chat_fn: Optional chat callable override (defaults to ``ollama.chat``).
        capture_fn: Optional screenshot callable override (defaults to ``capture_screen_png``).

    Returns:
        Tuple of ``(get_active_window, inspect_screen)``.
    """
    chat = chat_fn or ollama.chat
    capture = capture_fn or capture_screen_png

    @tool(tier=0, group="vision", timeout=30.0)
    def inspect_screen(
        question: str = "Describe what is on screen.",
        target: str = "active",
    ) -> str:
        """Capture the active window or full screen and ask the vision model about it.

        Args:
            question: Question or instruction for analyzing the captured image.
            target: What to capture, either ``"active"`` or ``"full"``.
        """
        prompt = (question or "").strip() or "Describe what is on screen."
        try:
            png_bytes = capture(target)
        except (ValueError, RuntimeError, OSError) as exc:
            return f"Could not capture screen: {exc}"

        kw: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [png_bytes],
                }
            ],
            "think": False,
        }
        try:
            response = chat(**kw)
        except ollama.ResponseError as exc:
            if "think" in str(exc).lower():
                kw.pop("think", None)
                try:
                    response = chat(**kw)
                except ollama.ResponseError as retry_exc:
                    return f"Could not inspect screen: {retry_exc}"
            else:
                return f"Could not inspect screen: {exc}"

        text = _extract_response_text(response)
        return text or "Vision model returned an empty response."

    return get_active_window, inspect_screen
