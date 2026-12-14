"""Unit tests for beyond.ui_pill."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from beyond import ui_pill
from beyond.ui_pill import PILL_BG, POLL_INTERVAL_MS, STATE_STYLES, StatusPill


class _FakeWidget:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs
        self.bindings: dict[str, object] = {}
        self.packed: dict[str, object] = {}
        self.config_calls: list[dict[str, object]] = []
        self.itemconfig_calls: list[tuple[object, dict[str, object]]] = []

    def pack(self, **kwargs: object) -> None:
        self.packed = kwargs

    def bind(self, event: str, handler: object) -> None:
        self.bindings[event] = handler

    def create_oval(self, *args: object, **kwargs: object) -> int:
        return 1

    def itemconfig(self, item_id: object, **kwargs: object) -> None:
        self.itemconfig_calls.append((item_id, kwargs))

    def config(self, **kwargs: object) -> None:
        self.config_calls.append(kwargs)


class _FakeRoot:
    def __init__(self) -> None:
        self.title_val: str | None = None
        self.overrideredirect_val: bool | None = None
        self.attributes_calls: list[tuple[object, ...]] = []
        self.configure_calls: list[dict[str, object]] = []
        self.bindings: dict[str, object] = {}
        self.geometry_calls: list[str] = []
        self.after_calls: list[tuple[int, object]] = []
        self.withdrawn = False
        self.deiconified = False
        self.quit_called = False
        self.destroyed = False
        self.mainloop_entered = threading.Event()
        self.stop_mainloop = threading.Event()
        self.screen_width = 1920
        self.req_width = 140
        self.x_pos = 1764
        self.y_pos = 16

    def title(self, value: str) -> None:
        self.title_val = value

    def overrideredirect(self, flag: bool) -> None:
        self.overrideredirect_val = flag

    def attributes(self, *args: object) -> None:
        self.attributes_calls.append(args)

    def configure(self, **kwargs: object) -> None:
        self.configure_calls.append(kwargs)

    def bind(self, event: str, handler: object) -> None:
        self.bindings[event] = handler

    def update_idletasks(self) -> None:
        pass

    def winfo_screenwidth(self) -> int:
        return self.screen_width

    def winfo_reqwidth(self) -> int:
        return self.req_width

    def winfo_x(self) -> int:
        return self.x_pos

    def winfo_y(self) -> int:
        return self.y_pos

    def geometry(self, spec: str) -> None:
        self.geometry_calls.append(spec)
        if spec.startswith("+"):
            parts = spec[1:].split("+")
            self.x_pos = int(parts[0])
            self.y_pos = int(parts[1])

    def after(self, ms: int, callback: object) -> None:
        self.after_calls.append((ms, callback))

    def withdraw(self) -> None:
        self.withdrawn = True

    def deiconify(self) -> None:
        self.deiconified = True
        self.withdrawn = False

    def quit(self) -> None:
        self.quit_called = True
        self.stop_mainloop.set()

    def destroy(self) -> None:
        self.destroyed = True
        self.stop_mainloop.set()

    def mainloop(self) -> None:
        self.mainloop_entered.set()
        self.stop_mainloop.wait(timeout=2.0)


def _make_fake_tk(root: _FakeRoot) -> SimpleNamespace:
    return SimpleNamespace(
        Tk=lambda: root,
        Frame=_FakeWidget,
        Canvas=_FakeWidget,
        Label=_FakeWidget,
    )


def test_disabled_pill_is_safe_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    import_called = False

    def fail_import() -> object:
        nonlocal import_called
        import_called = True
        raise AssertionError("tkinter should not be imported when disabled")

    monkeypatch.setattr(ui_pill, "_import_tkinter", fail_import)

    pill = StatusPill(enabled=False)
    pill.start()
    assert pill.current_state() == "idle"
    pill.set_state("listening")
    assert pill.current_state() == "listening"
    pill.set_visible(False)
    pill.set_visible(True)
    pill.close()
    assert not import_called


def test_headless_tkinter_failure_falls_back_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_tk() -> object:
        raise RuntimeError("no display name and no $DISPLAY environment variable")

    monkeypatch.setattr(
        ui_pill,
        "_import_tkinter",
        lambda: SimpleNamespace(Tk=broken_tk),
    )

    pill = StatusPill(enabled=True)
    pill.start()
    assert pill._tk_available is False
    pill.set_state("thinking")
    assert pill.current_state() == "thinking"
    pill.set_visible(False)
    pill.close()


def test_invalid_state_raises_value_error() -> None:
    pill = StatusPill(enabled=False)
    with pytest.raises(ValueError, match="Unsupported pill state"):
        pill.set_state("broken")


def test_pill_setup_state_visibility_and_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _FakeRoot()
    monkeypatch.setattr(ui_pill, "_import_tkinter", lambda: _make_fake_tk(root))

    pill = StatusPill(enabled=True, title="Beyond")
    pill.start()
    assert root.mainloop_entered.wait(timeout=1.0)

    try:
        assert pill._thread is not None
        assert pill._thread.daemon is True
        assert root.title_val == "Beyond"
        assert root.overrideredirect_val is True
        assert ("-topmost", True) in root.attributes_calls
        assert {"bg": PILL_BG} in root.configure_calls
        # 1920 - 140 - 16 = 1764
        assert root.geometry_calls[0] == "+1764+16"
        assert root.after_calls[0][0] == POLL_INTERVAL_MS

        for state, (expected_color, expected_label) in STATE_STYLES.items():
            t = threading.Thread(target=pill.set_state, args=(state,))
            t.start()
            t.join()
            assert pill.current_state() == state
            pill._poll_queue()
            assert pill._canvas.itemconfig_calls[-1][1]["fill"] == expected_color
            assert pill._label.config_calls[-1]["text"] == f"Beyond · {expected_label}"

        pill.set_visible(False)
        pill._poll_queue()
        assert root.withdrawn is True

        pill.set_visible(True)
        pill._poll_queue()
        assert root.deiconified is True
        assert root.withdrawn is False

        after_count_before_close = len(root.after_calls)
        pill.close()
        # Simulate UI thread draining the close command if still running
        if not root.destroyed:
            pill._poll_queue()
        assert root.quit_called is True
        assert root.destroyed is True
        assert len(root.after_calls) == after_count_before_close
    finally:
        root.stop_mainloop.set()
        pill.close()


@pytest.mark.parametrize("state", ["speaking", "thinking"])
def test_single_click_invokes_on_interrupt_when_active(
    monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    root = _FakeRoot()
    monkeypatch.setattr(ui_pill, "_import_tkinter", lambda: _make_fake_tk(root))
    on_interrupt = MagicMock()

    pill = StatusPill(on_interrupt=on_interrupt, enabled=True)
    pill.start()
    assert root.mainloop_entered.wait(timeout=1.0)

    try:
        pill.set_state(state)
        pill._poll_queue()

        pill._on_press(SimpleNamespace(x_root=1800, y_root=20))
        pill._on_motion(SimpleNamespace(x_root=1801, y_root=21))
        pill._on_release(SimpleNamespace(x_root=1801, y_root=21))

        on_interrupt.assert_called_once_with()
    finally:
        root.stop_mainloop.set()
        pill.close()


@pytest.mark.parametrize("state", ["idle", "listening", "dnd"])
def test_single_click_does_not_interrupt_in_non_active_states(
    monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    root = _FakeRoot()
    monkeypatch.setattr(ui_pill, "_import_tkinter", lambda: _make_fake_tk(root))
    on_interrupt = MagicMock()

    pill = StatusPill(on_interrupt=on_interrupt, enabled=True)
    pill.start()
    assert root.mainloop_entered.wait(timeout=1.0)

    try:
        pill.set_state(state)
        pill._poll_queue()

        pill._on_press(SimpleNamespace(x_root=1800, y_root=20))
        pill._on_release(SimpleNamespace(x_root=1800, y_root=20))

        on_interrupt.assert_not_called()
    finally:
        root.stop_mainloop.set()
        pill.close()


def test_drag_moves_window_and_suppresses_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _FakeRoot()
    monkeypatch.setattr(ui_pill, "_import_tkinter", lambda: _make_fake_tk(root))
    on_interrupt = MagicMock()

    pill = StatusPill(on_interrupt=on_interrupt, enabled=True)
    pill.start()
    assert root.mainloop_entered.wait(timeout=1.0)

    try:
        pill.set_state("speaking")
        pill._poll_queue()

        pill._on_press(SimpleNamespace(x_root=1800, y_root=20))
        pill._on_motion(SimpleNamespace(x_root=1820, y_root=50))
        pill._on_release(SimpleNamespace(x_root=1820, y_root=50))

        on_interrupt.assert_not_called()
        # Initial x=1764, y=16; moved by dx=+20, dy=+30 -> +1784+46
        assert root.geometry_calls[-1] == "+1784+46"
    finally:
        root.stop_mainloop.set()
        pill.close()


def test_on_interrupt_exception_is_contained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _FakeRoot()
    monkeypatch.setattr(ui_pill, "_import_tkinter", lambda: _make_fake_tk(root))

    def failing_interrupt() -> None:
        raise RuntimeError("boom")

    pill = StatusPill(on_interrupt=failing_interrupt, enabled=True)
    pill.start()
    assert root.mainloop_entered.wait(timeout=1.0)

    try:
        pill.set_state("thinking")
        pill._poll_queue()
        pill._on_press(SimpleNamespace(x_root=1800, y_root=20))
        pill._on_release(SimpleNamespace(x_root=1800, y_root=20))
    finally:
        root.stop_mainloop.set()
        pill.close()


def test_trigger_stop_and_toggle_mute(monkeypatch: pytest.MonkeyPatch) -> None:
    on_stop = MagicMock()
    on_mute = MagicMock()
    pill = StatusPill(enabled=False, on_stop=on_stop, on_mute=on_mute)

    assert pill.is_muted is False
    pill.trigger_stop()
    on_stop.assert_called_once_with()

    assert pill.toggle_mute() is True
    assert pill.is_muted is True
    assert pill.toggle_mute() is False
    assert pill.is_muted is False
    assert [c.args for c in on_mute.call_args_list] == [(True,), (False,)]


def test_pill_stop_and_mute_buttons_and_exception_containment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _FakeRoot()
    fake_tk = _make_fake_tk(root)
    fake_tk.Button = _FakeWidget
    monkeypatch.setattr(ui_pill, "_import_tkinter", lambda: fake_tk)

    on_stop = MagicMock(side_effect=RuntimeError("stop boom"))
    on_mute = MagicMock(side_effect=RuntimeError("mute boom"))
    pill = StatusPill(enabled=True, on_stop=on_stop, on_mute=on_mute)
    pill.start()
    assert root.mainloop_entered.wait(timeout=1.0)

    try:
        assert pill._mute_btn is not None
        pill.trigger_stop()
        on_stop.assert_called_once_with()

        assert pill.toggle_mute() is True
        on_mute.assert_called_once_with(True)
        pill._poll_queue()
        assert pill._mute_btn.config_calls[-1]["text"] == "Unmute"
    finally:
        root.stop_mainloop.set()
        pill.close()
