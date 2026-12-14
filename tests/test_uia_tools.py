"""Headless unit tests for beyond.tools.uia."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import pytest

from beyond.tools.meta import ToolDispatcher, get_tool_meta
from beyond.tools.uia import (
    ComtypesUIABackend,
    UIAControl,
    UIAUnavailableError,
    make_uia_tools,
)


@dataclass
class FakeUIABackend:
    """In-memory mock UIABackend for headless tests."""

    windows: dict[str, list[UIAControl | dict[str, Any]]] = field(default_factory=dict)
    clicks: list[tuple[str, str, str | None]] = field(default_factory=list)
    typed: list[tuple[str, str, str, bool]] = field(default_factory=list)
    last_inspect_args: tuple[str, int, int] | None = None
    raise_error: Exception | None = None

    def inspect_window(
        self,
        query: str,
        *,
        max_depth: int = 3,
        max_controls: int = 40,
    ) -> tuple[str, list[UIAControl | dict[str, Any]]]:
        if self.raise_error is not None:
            raise self.raise_error
        self.last_inspect_args = (query, max_depth, max_controls)
        for title, controls in self.windows.items():
            if query.lower() in title.lower():
                return title, controls[:max_controls]
        raise LookupError(f"No open window matching '{query}'.")

    def click_control(
        self,
        window_query: str,
        control_name: str,
        *,
        control_type: str | None = None,
    ) -> str:
        if self.raise_error is not None:
            raise self.raise_error
        self.clicks.append((window_query, control_name, control_type))
        return f"Clicked '{control_name}' in '{window_query}'."

    def type_control(
        self,
        window_query: str,
        control_name: str,
        text: str,
        *,
        clear_first: bool = False,
    ) -> str:
        if self.raise_error is not None:
            raise self.raise_error
        self.typed.append((window_query, control_name, text, clear_first))
        return f"Typed into '{control_name}' in '{window_query}'."


def test_uia_tool_metadata() -> None:
    inspect_fn, click_fn, type_fn = make_uia_tools(backend=FakeUIABackend())

    inspect_meta = get_tool_meta(inspect_fn)
    click_meta = get_tool_meta(click_fn)
    type_meta = get_tool_meta(type_fn)

    assert inspect_meta is not None
    assert (inspect_meta.name, inspect_meta.tier, inspect_meta.group, inspect_meta.timeout) == (
        "ui_inspect_window",
        0,
        "windows",
        10.0,
    )
    assert click_meta is not None
    assert (click_meta.name, click_meta.tier, click_meta.group, click_meta.timeout) == (
        "ui_click_control",
        2,
        "windows",
        10.0,
    )
    assert type_meta is not None
    assert (type_meta.name, type_meta.tier, type_meta.group, type_meta.timeout) == (
        "ui_type_control",
        2,
        "windows",
        10.0,
    )


def test_uia_dispatcher_enforces_tier2_confirmation() -> None:
    backend = FakeUIABackend(
        windows={"Notepad": [UIAControl(name="Save", control_type="button", automation_id="btnSave")]}
    )
    inspect_fn, click_fn, type_fn = make_uia_tools(backend=backend)
    dispatcher = ToolDispatcher(
        {
            "ui_inspect_window": inspect_fn,
            "ui_click_control": click_fn,
            "ui_type_control": type_fn,
        }
    )

    inspect_res = dispatcher.dispatch("ui_inspect_window", {"query": "Notepad"})
    assert inspect_res.ok is True
    assert "Save [button] #btnSave" in inspect_res.output

    blocked_click = dispatcher.dispatch(
        "ui_click_control", {"window_query": "Notepad", "control_name": "Save"}
    )
    assert blocked_click.ok is False
    assert blocked_click.output.startswith("CONFIRM_REQUIRED:")
    assert backend.clicks == []

    allowed_click = dispatcher.dispatch(
        "ui_click_control",
        {"window_query": "Notepad", "control_name": "Save"},
        confirmed=True,
    )
    assert allowed_click.ok is True
    assert backend.clicks == [("Notepad", "Save", None)]

    blocked_type = dispatcher.dispatch(
        "ui_type_control",
        {"window_query": "Notepad", "control_name": "Editor", "text": "hello"},
    )
    assert blocked_type.ok is False
    assert blocked_type.output.startswith("CONFIRM_REQUIRED:")

    allowed_type = dispatcher.dispatch(
        "ui_type_control",
        {"window_query": "Notepad", "control_name": "Editor", "text": "hello", "clear_first": True},
        confirmed=True,
    )
    assert allowed_type.ok is True
    assert backend.typed == [("Notepad", "Editor", "hello", True)]


def test_ui_inspect_window_formatting_clamping_and_validation() -> None:
    backend = FakeUIABackend(
        windows={
            "Calculator": [
                UIAControl(name="Seven", control_type="button", automation_id="num7Button"),
                {"name": "Display", "control_type": "text"},
            ],
            "EmptyWin": [],
        }
    )
    inspect_fn, _, _ = make_uia_tools(backend=backend)

    assert "specify a window" in inspect_fn("  ").lower()

    out = inspect_fn("calc", max_depth=99, max_controls=250)
    assert backend.last_inspect_args == ("calc", 6, 100)
    assert "Controls in 'Calculator':" in out
    assert "Seven [button] #num7Button" in out
    assert "Display [text]" in out

    assert inspect_fn("EmptyWin") == "No UI controls found in 'EmptyWin'."
    assert "Could not inspect window:" in inspect_fn("Missing")


def test_ui_click_and_type_validation_and_error_handling() -> None:
    backend = FakeUIABackend()
    _, click_fn, type_fn = make_uia_tools(backend=backend)

    assert "specify a window" in click_fn("", "OK").lower()
    assert "specify a control" in click_fn("Notepad", "  ").lower()
    assert "specify a window" in type_fn("", "Edit", "hi").lower()
    assert "specify a control" in type_fn("Notepad", "", "hi").lower()

    ok_click = click_fn("Settings", "Apply", control_type=" button ")
    assert ok_click == "Clicked 'Apply' in 'Settings'."
    assert backend.clicks == [("Settings", "Apply", "button")]

    ok_type = type_fn("Settings", "Search", "wifi", clear_first=True)
    assert ok_type == "Typed into 'Search' in 'Settings'."
    assert backend.typed == [("Settings", "Search", "wifi", True)]

    backend.raise_error = UIAUnavailableError("COM unavailable")
    assert "Could not click control: COM unavailable" == click_fn("Settings", "Apply")
    assert "Could not type into control: COM unavailable" == type_fn("Settings", "Search", "wifi")


def test_default_backend_graceful_fallback_when_com_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspect_fn, click_fn, type_fn = make_uia_tools()

    def _fail_com(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("UIAutomationCore.dll not available in headless environment")

    monkeypatch.setattr(ComtypesUIABackend, "_ensure_uia", _fail_com)

    assert "Could not inspect window:" in inspect_fn("Notepad")
    assert "Could not click control:" in click_fn("Notepad", "Save")
    assert "Could not type into control:" in type_fn("Notepad", "Editor", "abc")


def test_comtypes_backend_walk_click_and_type_with_mock_com(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    btn_pattern = MagicMock()
    btn_raw = MagicMock()
    btn_raw.QueryInterface.return_value = btn_pattern

    edit_pattern = MagicMock()
    edit_pattern.CurrentValue = "old-"
    edit_raw = MagicMock()
    edit_raw.QueryInterface.return_value = edit_pattern

    btn_elem = MagicMock(
        CurrentName="Save",
        CurrentLocalizedControlType="button",
        CurrentAutomationId="btnSave",
    )
    btn_elem.GetCurrentPattern.return_value = btn_raw

    edit_elem = MagicMock(
        CurrentName="Editor",
        CurrentLocalizedControlType="edit",
        CurrentAutomationId="txtMain",
    )
    edit_elem.GetCurrentPattern.return_value = edit_raw

    root_elem = MagicMock()
    walker = MagicMock()
    walker.GetFirstChildElement.side_effect = lambda el: btn_elem if el is root_elem else None
    walker.GetNextSiblingElement.side_effect = lambda el: edit_elem if el is btn_elem else None

    uia = MagicMock()
    uia.ControlViewWalker = walker
    uia.ElementFromHandle.return_value = root_elem

    gen = MagicMock()
    monkeypatch.setattr("beyond.tools._uia_com._find_window", lambda q: (101, "Notepad"))

    backend = ComtypesUIABackend()
    monkeypatch.setattr(backend, "_ensure_uia", lambda: (uia, gen))

    title, controls = backend.inspect_window("Notepad", max_depth=2, max_controls=10)
    assert title == "Notepad"
    assert [c.name for c in controls] == ["Save", "Editor"]

    assert backend.click_control("Notepad", "save") == "Clicked 'Save' in 'Notepad'."
    btn_pattern.Invoke.assert_called_once_with()

    assert backend.type_control("Notepad", "editor", "new", clear_first=False) == (
        "Typed into 'Editor' in 'Notepad'."
    )
    edit_pattern.SetValue.assert_called_once_with("old-new")

    assert backend.type_control("Notepad", "editor", "fresh", clear_first=True) == (
        "Typed into 'Editor' in 'Notepad'."
    )
    edit_pattern.SetValue.assert_called_with("fresh")
