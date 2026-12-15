"""comtypes-backed Windows UI Automation backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from beyond.tools.windows import _find_window

__all__ = [
    "ComtypesUIABackend",
    "UIABackend",
    "UIAControl",
    "UIAUnavailableError",
]

_UIA_INVOKE_PATTERN_ID = 10000
_UIA_VALUE_PATTERN_ID = 10002
_UIA_SELECTION_ITEM_PATTERN_ID = 10010
_UIA_TOGGLE_PATTERN_ID = 10015


class UIAUnavailableError(RuntimeError):
    """Raised when Windows UI Automation COM interfaces are unavailable."""


@dataclass(frozen=True, slots=True)
class UIAControl:
    """Lightweight representation of a UI Automation control element."""

    name: str
    control_type: str = ""
    automation_id: str = ""
    depth: int = 0


class UIABackend(Protocol):
    """Protocol for injectable Windows UI Automation backends."""

    def inspect_window(
        self,
        query: str,
        *,
        max_depth: int = 3,
        max_controls: int = 40,
    ) -> tuple[str, Sequence[UIAControl | Mapping[str, Any]]]:
        """Return ``(window_title, controls)`` for a matching window."""

    def click_control(
        self,
        window_query: str,
        control_name: str,
        *,
        control_type: str | None = None,
    ) -> str:
        """Click or invoke a named control in a matching window."""

    def type_control(
        self,
        window_query: str,
        control_name: str,
        text: str,
        *,
        clear_first: bool = False,
    ) -> str:
        """Enter text into a named control in a matching window."""


class ComtypesUIABackend:
    """Windows UI Automation backend powered by ``comtypes`` and ``UIAutomationCore``."""

    def __init__(self) -> None:
        self._uia: Any = None
        self._gen: Any = None

    def _ensure_uia(self) -> tuple[Any, Any]:
        if self._uia is not None and self._gen is not None:
            return self._uia, self._gen
        try:
            import comtypes
            import comtypes.client

            try:
                comtypes.CoInitialize()
            except OSError:
                pass
            gen = comtypes.client.GetModule("UIAutomationCore.dll")
            uia = comtypes.client.CreateObject(
                "{ff48dba4-60ef-4201-aa87-54103eef594e}",
                interface=gen.IUIAutomation,
            )
        except Exception as exc:
            raise UIAUnavailableError(f"Windows UI Automation is unavailable: {exc}") from exc
        self._uia = uia
        self._gen = gen
        return uia, gen

    def _resolve_window(self, query: str) -> tuple[int, str, Any, tuple[Any, Any]]:
        uia, gen = self._ensure_uia()
        match = _find_window(query)
        if match is None:
            raise LookupError(f"No open window matching '{query}'.")
        hwnd, title = match
        root = uia.ElementFromHandle(hwnd)
        if root is None:
            raise RuntimeError(f"Could not attach UI Automation to '{title}'.")
        return hwnd, title, root, (uia, gen)

    def _walk_controls(
        self,
        uia: Any,
        root: Any,
        *,
        max_depth: int,
        max_controls: int,
    ) -> list[tuple[UIAControl, Any]]:
        walker = uia.ControlViewWalker
        collected: list[tuple[UIAControl, Any]] = []
        stack: list[tuple[Any, int]] = [(root, 0)]

        while stack and len(collected) < max_controls:
            element, depth = stack.pop(0)
            if depth > 0:
                try:
                    name = (getattr(element, "CurrentName", "") or "").strip()
                    ctype = (getattr(element, "CurrentLocalizedControlType", "") or "").strip()
                    auto_id = (getattr(element, "CurrentAutomationId", "") or "").strip()
                except Exception:
                    continue
                if name or auto_id:
                    collected.append(
                        (
                            UIAControl(
                                name=name or auto_id,
                                control_type=ctype,
                                automation_id=auto_id,
                                depth=depth,
                            ),
                            element,
                        )
                    )
            if depth >= max_depth:
                continue
            try:
                child = walker.GetFirstChildElement(element)
            except Exception:
                child = None
            while child is not None and len(collected) + len(stack) < max_controls * 2:
                stack.append((child, depth + 1))
                try:
                    child = walker.GetNextSiblingElement(child)
                except Exception:
                    child = None

        return collected

    def _find_element(
        self,
        uia: Any,
        root: Any,
        control_name: str,
        control_type: str | None = None,
    ) -> tuple[UIAControl, Any]:
        needle = control_name.strip().lower()
        type_needle = control_type.strip().lower() if control_type else None
        items = self._walk_controls(uia, root, max_depth=6, max_controls=150)

        def _matches_type(ctrl: UIAControl) -> bool:
            return type_needle is None or type_needle in ctrl.control_type.lower()

        for ctrl, elem in items:
            if ctrl.name.lower() == needle and _matches_type(ctrl):
                return ctrl, elem
        for ctrl, elem in items:
            if needle in ctrl.name.lower() and _matches_type(ctrl):
                return ctrl, elem
        raise LookupError(f"No control matching '{control_name}' found.")

    def inspect_window(
        self,
        query: str,
        *,
        max_depth: int = 3,
        max_controls: int = 40,
    ) -> tuple[str, list[UIAControl]]:
        _, title, root, (uia, _) = self._resolve_window(query)
        items = self._walk_controls(uia, root, max_depth=max_depth, max_controls=max_controls)
        return title, [ctrl for ctrl, _ in items]

    def click_control(
        self,
        window_query: str,
        control_name: str,
        *,
        control_type: str | None = None,
    ) -> str:
        _, title, root, (uia, gen) = self._resolve_window(window_query)
        ctrl, elem = self._find_element(uia, root, control_name, control_type)

        for pattern_id, iface_name, method_name in (
            (_UIA_INVOKE_PATTERN_ID, "IUIAutomationInvokePattern", "Invoke"),
            (_UIA_TOGGLE_PATTERN_ID, "IUIAutomationTogglePattern", "Toggle"),
            (_UIA_SELECTION_ITEM_PATTERN_ID, "IUIAutomationSelectionItemPattern", "Select"),
        ):
            iface = getattr(gen, iface_name, None)
            if iface is None:
                continue
            try:
                raw = elem.GetCurrentPattern(pattern_id)
                if raw is not None:
                    pattern = raw.QueryInterface(iface)
                    getattr(pattern, method_name)()
                    return f"Clicked '{ctrl.name}' in '{title}'."
            except Exception:
                continue

        elem.SetFocus()
        return f"Focused '{ctrl.name}' in '{title}'."

    def type_control(
        self,
        window_query: str,
        control_name: str,
        text: str,
        *,
        clear_first: bool = False,
    ) -> str:
        _, title, root, (uia, gen) = self._resolve_window(window_query)
        ctrl, elem = self._find_element(uia, root, control_name)
        iface = getattr(gen, "IUIAutomationValuePattern", None)
        if iface is None:
            raise UIAUnavailableError("IUIAutomationValuePattern is not available.")
        raw = elem.GetCurrentPattern(_UIA_VALUE_PATTERN_ID)
        if raw is None:
            raise RuntimeError(f"Control '{ctrl.name}' does not support text entry.")
        pattern = raw.QueryInterface(iface)
        new_value = text if clear_first else f"{getattr(pattern, 'CurrentValue', '') or ''}{text}"
        pattern.SetValue(new_value)
        return f"Typed into '{ctrl.name}' in '{title}'."
