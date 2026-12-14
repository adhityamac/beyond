"""Windows UI Automation (UIA) tools with an injectable/mockable backend."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from beyond.tools._uia_com import (
    ComtypesUIABackend,
    UIABackend,
    UIAControl,
    UIAUnavailableError,
)
from beyond.tools.meta import tool

__all__ = [
    "ComtypesUIABackend",
    "UIABackend",
    "UIAControl",
    "UIAUnavailableError",
    "make_uia_tools",
]


def _format_control(item: UIAControl | Mapping[str, Any]) -> str:
    if isinstance(item, UIAControl):
        name, ctype, auto_id = item.name, item.control_type, item.automation_id
    else:
        name = str(item.get("name", "")).strip()
        ctype = str(item.get("control_type", "")).strip()
        auto_id = str(item.get("automation_id", "")).strip()

    parts = [name or "(unnamed)"]
    if ctype:
        parts.append(f"[{ctype}]")
    if auto_id:
        parts.append(f"#{auto_id}")
    return " ".join(parts)


def make_uia_tools(
    backend: UIABackend | None = None,
) -> tuple[Callable[..., str], Callable[..., str], Callable[..., str]]:
    """Create Windows UI Automation tool callables with an optional injectable backend.

    Args:
        backend: Optional ``UIABackend`` implementation. Defaults to
            :class:`ComtypesUIABackend` with lazy COM initialization.

    Returns:
        Tuple of ``(ui_inspect_window, ui_click_control, ui_type_control)``.
    """
    active_backend: UIABackend = backend if backend is not None else ComtypesUIABackend()

    @tool(tier=0, group="windows", timeout=10.0)
    def ui_inspect_window(
        query: str,
        max_depth: int = 3,
        max_controls: int = 40,
    ) -> str:
        """Inspect UI Automation controls inside a matching open window.

        Args:
            query: Case-insensitive window title or substring to match.
            max_depth: Maximum control tree depth to traverse (1 to 6).
            max_controls: Maximum number of controls to return (1 to 100).
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return "Please specify a window title to inspect."

        depth = max(1, min(int(max_depth), 6))
        limit = max(1, min(int(max_controls), 100))
        try:
            title, controls = active_backend.inspect_window(
                cleaned, max_depth=depth, max_controls=limit
            )
        except (UIAUnavailableError, LookupError, RuntimeError, OSError, ValueError) as exc:
            return f"Could not inspect window: {exc}"

        if not controls:
            return f"No UI controls found in '{title}'."
        formatted = "; ".join(_format_control(c) for c in controls[:limit])
        return f"Controls in '{title}': {formatted}."

    @tool(tier=2, group="windows", timeout=10.0)
    def ui_click_control(
        window_query: str,
        control_name: str,
        control_type: str | None = None,
    ) -> str:
        """Click or invoke a named UI control in a matching window.

        Args:
            window_query: Case-insensitive window title or substring to match.
            control_name: Control name or substring to match.
            control_type: Optional localized control type filter (e.g. "button").
        """
        w_query = (window_query or "").strip()
        if not w_query:
            return "Please specify a window title."
        c_name = (control_name or "").strip()
        if not c_name:
            return "Please specify a control name to click."
        c_type = control_type.strip() if isinstance(control_type, str) and control_type.strip() else None

        try:
            return active_backend.click_control(w_query, c_name, control_type=c_type)
        except (UIAUnavailableError, LookupError, RuntimeError, OSError, ValueError) as exc:
            return f"Could not click control: {exc}"

    @tool(tier=2, group="windows", timeout=10.0)
    def ui_type_control(
        window_query: str,
        control_name: str,
        text: str,
        clear_first: bool = False,
    ) -> str:
        """Type or set text in a named UI control in a matching window.

        Args:
            window_query: Case-insensitive window title or substring to match.
            control_name: Target edit control name or substring.
            text: Text to enter into the control.
            clear_first: Replace existing control value when True, append when False.
        """
        w_query = (window_query or "").strip()
        if not w_query:
            return "Please specify a window title."
        c_name = (control_name or "").strip()
        if not c_name:
            return "Please specify a control name to type into."

        try:
            return active_backend.type_control(
                w_query, c_name, text, clear_first=bool(clear_first)
            )
        except (UIAUnavailableError, LookupError, RuntimeError, OSError, ValueError) as exc:
            return f"Could not type into control: {exc}"

    return ui_inspect_window, ui_click_control, ui_type_control
