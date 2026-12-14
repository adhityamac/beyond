"""Unit tests for beyond.tray."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beyond import tray  # noqa: E402
from beyond.tray import TrayController  # noqa: E402


class _FakeMenuItem:
    def __init__(self, text: str, action: object) -> None:
        self.text = text
        self.action = action


class _FakeMenu:
    SEPARATOR = object()

    def __init__(self, *items: object) -> None:
        self.items = list(items)


class _FakeIcon:
    def __init__(
        self,
        name: str,
        icon: object,
        title: str,
        menu: _FakeMenu,
        run_error: Exception | None = None,
    ) -> None:
        self.name = name
        self.icon = icon
        self.title = title
        self.menu = menu
        self.run_error = run_error
        self.started = threading.Event()
        self.stopped = threading.Event()
        self.run_calls = 0
        self.stop_calls = 0

    def run(self) -> None:
        self.run_calls += 1
        if self.run_error is not None:
            raise self.run_error
        self.started.set()
        self.stopped.wait(timeout=2.0)

    def stop(self) -> None:
        self.stop_calls += 1
        self.stopped.set()


def _make_fake_pystray(
    created_icons: list[_FakeIcon] | None = None,
    run_error: Exception | None = None,
) -> SimpleNamespace:
    icons = created_icons if created_icons is not None else []

    def _icon_cls(name: str, icon: object, title: str, menu: _FakeMenu) -> _FakeIcon:
        inst = _FakeIcon(name, icon, title, menu, run_error=run_error)
        icons.append(inst)
        return inst

    return SimpleNamespace(
        Icon=_icon_cls,
        Menu=_FakeMenu,
        MenuItem=_FakeMenuItem,
    )


def test_tray_disabled_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    import_spy = MagicMock()
    monkeypatch.setattr(tray, "_import_pystray", import_spy)

    ctrl = TrayController(enabled=False)
    assert ctrl.is_running() is False
    ctrl.start()
    assert ctrl.is_running() is False
    ctrl.stop()
    assert ctrl.is_running() is False
    import_spy.assert_not_called()


def test_tray_missing_pystray_falls_back_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_import_error() -> object:
        raise ImportError("No module named 'pystray'")

    monkeypatch.setattr(tray, "_import_pystray", _raise_import_error)

    ctrl = TrayController(enabled=True)
    ctrl.start()
    assert ctrl.is_running() is False
    ctrl.stop()
    assert ctrl.is_running() is False


def test_tray_display_unavailable_falls_back_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    icons: list[_FakeIcon] = []
    fake_pystray = _make_fake_pystray(icons, run_error=RuntimeError("No display"))
    monkeypatch.setattr(tray, "_import_pystray", lambda: fake_pystray)

    ctrl = TrayController(enabled=True, icon_factory=lambda: "fake-img")
    ctrl.start()
    assert ctrl.is_running() is False
    assert len(icons) == 1
    assert icons[0].run_calls == 1
    ctrl.stop()
    assert ctrl.is_running() is False


def test_tray_start_stop_and_idempotency(monkeypatch: pytest.MonkeyPatch) -> None:
    icons: list[_FakeIcon] = []
    fake_pystray = _make_fake_pystray(icons)
    monkeypatch.setattr(tray, "_import_pystray", lambda: fake_pystray)

    ctrl = TrayController(enabled=True, icon_factory=lambda: "custom-image")
    try:
        ctrl.start()
        assert len(icons) == 1
        assert icons[0].started.wait(timeout=1.0)
        assert ctrl.is_running() is True
        assert icons[0].name == "beyond"
        assert icons[0].title == "Beyond"
        assert icons[0].icon == "custom-image"

        # Calling start() again while running is a no-op.
        ctrl.start()
        assert len(icons) == 1
        assert ctrl.is_running() is True
    finally:
        ctrl.stop()

    assert ctrl.is_running() is False
    assert icons[0].stop_calls == 1

    # Repeated stop() is safe.
    ctrl.stop()
    assert ctrl.is_running() is False


def test_tray_default_icon_factory_uses_pillow(monkeypatch: pytest.MonkeyPatch) -> None:
    icons: list[_FakeIcon] = []
    fake_pystray = _make_fake_pystray(icons)
    monkeypatch.setattr(tray, "_import_pystray", lambda: fake_pystray)

    ctrl = TrayController(enabled=True)
    try:
        ctrl.start()
        assert len(icons) == 1
        assert icons[0].started.wait(timeout=1.0)
        assert getattr(icons[0].icon, "size", None) == (64, 64)
    finally:
        ctrl.stop()


def test_tray_menu_callbacks_and_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    icons: list[_FakeIcon] = []
    fake_pystray = _make_fake_pystray(icons)
    monkeypatch.setattr(tray, "_import_pystray", lambda: fake_pystray)

    on_pill = MagicMock()
    on_dnd = MagicMock(side_effect=RuntimeError("boom"))
    on_wake = MagicMock()
    on_quit = MagicMock()

    ctrl = TrayController(
        enabled=True,
        on_toggle_pill=on_pill,
        on_toggle_dnd=on_dnd,
        on_toggle_wake=on_wake,
        on_quit=on_quit,
        icon_factory=lambda: "img",
    )
    ctrl.start()
    assert icons[0].started.wait(timeout=1.0)

    menu_items = {
        item.text: item.action
        for item in icons[0].menu.items
        if isinstance(item, _FakeMenuItem)
    }
    assert set(menu_items.keys()) == {
        "Toggle Pill",
        "Toggle DND",
        "Toggle Wake Word",
        "Quit",
    }

    menu_items["Toggle Pill"](icons[0], None)
    menu_items["Toggle DND"](icons[0], None)  # Should not raise even if callback fails
    menu_items["Toggle Wake Word"](icons[0], None)
    on_pill.assert_called_once()
    on_dnd.assert_called_once()
    on_wake.assert_called_once()

    # Quit invokes on_quit and stops the controller.
    menu_items["Quit"](icons[0], None)
    on_quit.assert_called_once()
    assert ctrl.is_running() is False
    assert icons[0].stop_calls == 1


def test_tray_trigger_stop_and_toggle_mute(monkeypatch: pytest.MonkeyPatch) -> None:
    icons: list[_FakeIcon] = []
    fake_pystray = _make_fake_pystray(icons)
    monkeypatch.setattr(tray, "_import_pystray", lambda: fake_pystray)

    on_stop = MagicMock()
    on_mute = MagicMock()
    ctrl = TrayController(
        enabled=True,
        on_stop=on_stop,
        on_mute=on_mute,
        icon_factory=lambda: "img",
    )
    try:
        ctrl.start()
        assert icons[0].started.wait(timeout=1.0)
        menu_items = {
            item.text: item.action
            for item in icons[0].menu.items
            if isinstance(item, _FakeMenuItem)
        }
        assert "Stop" in menu_items
        assert "Toggle Mute" in menu_items

        menu_items["Stop"](icons[0], None)
        on_stop.assert_called_once_with()

        assert ctrl.toggle_mute() is True
        assert ctrl.toggle_mute() is False
        assert [c.args for c in on_mute.call_args_list] == [(True,), (False,)]
    finally:
        ctrl.stop()


def test_tray_stop_and_mute_exception_containment() -> None:
    ctrl = TrayController(
        enabled=False,
        on_stop=MagicMock(side_effect=RuntimeError("stop boom")),
        on_mute=MagicMock(side_effect=RuntimeError("mute boom")),
    )
    ctrl.trigger_stop()
    assert ctrl.toggle_mute() is True
    assert ctrl.toggle_mute() is False
