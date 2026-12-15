"""Unit tests for the PySide6 Floating HUD and unified turn-queue session."""

from __future__ import annotations

import os
import queue
import signal
import threading
import time
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from beyond.core.events import (
    ConfirmationRequested,
    ConfirmationResolved,
    EventBus,
    TurnToken,
)
from beyond.ui.hud import BeyondHud
from beyond.ui.session import attach_hud_events, run_hud_loop


def _pump_events() -> None:
    app = QApplication.instance()
    if app is not None:
        app.processEvents()


def test_hud_disabled_is_safe_noop() -> None:
    hud = BeyondHud(enabled=False)
    hud.start()
    hud.set_state("listening")
    hud.set_visible(False)
    hud.push_level(0.8)
    hud.push_token("hi", role="user", done=True)
    hud.show_confirmation("trash_file", "path=a.txt", 10.0)
    assert hud.current_state() == "listening"
    assert hud.is_visible() is False
    assert hud.exec_loop() == 0
    hud.close()


def test_hud_offscreen_state_transcript_input_and_confirm() -> None:
    submitted: list[str] = []
    confirmed: list[bool] = []
    interrupted: list[bool] = []

    hud = BeyondHud(
        on_interrupt=lambda: interrupted.append(True),
        on_text=submitted.append,
        on_confirm=confirmed.append,
        enabled=True,
        title="Beyond",
    )
    hud.start()
    try:
        assert hud._widget is not None
        hud._widget.waveform._tick()
        hud.set_state("listening")
        hud.push_level(0.6)
        _pump_events()
        assert "Listening" in hud._widget._state_label.text()

        # Streaming user + assistant tokens
        hud.push_token("what is 2+2?", role="user", done=True)
        hud.push_token("It is ", role="assistant", done=False)
        hud.push_token("4.", role="assistant", done=True)
        _pump_events()
        assert hud._widget.drawer._feed_layout.count() >= 3

        # Quick text input
        hud._widget.drawer._input.setText("hello hud")
        hud._widget.drawer._submit_input()
        _pump_events()
        assert submitted == ["hello hud"]

        # Tier-2 confirmation card auto-expands and emits decision
        hud.show_confirmation("trash_file", "path=notes.txt", timeout_s=15.0)
        _pump_events()
        assert hud._widget._expanded is True
        assert hud._widget.drawer.confirm_card.isVisible()

        hud._widget.drawer.confirm_card._approve_btn.click()
        _pump_events()
        assert confirmed == [True]
        assert not hud._widget.drawer.confirm_card.isVisible()
    finally:
        hud.close()
        _pump_events()


def test_attach_hud_events_routes_bus_events() -> None:
    calls: list[tuple[str, Any]] = []

    class FakeHud:
        def push_token(self, text: str, role: str = "assistant", done: bool = False) -> None:
            calls.append(("token", (text, role, done)))

        def show_confirmation(self, tool_name: str, args_summary: str, timeout_s: float) -> None:
            calls.append(("confirm_show", (tool_name, args_summary, timeout_s)))

        def hide_confirmation(self) -> None:
            calls.append(("confirm_hide", None))

    bus = EventBus()
    attach_hud_events(bus, FakeHud())
    bus.publish(TurnToken(text="hi", role="user", done=True))
    bus.publish(ConfirmationRequested(tool_name="trash_file", args_summary="p=1", timeout_s=12.0))
    bus.publish(ConfirmationResolved(tool_name="trash_file", approved=True))

    assert calls == [
        ("token", ("hi", "user", True)),
        ("confirm_show", ("trash_file", "p=1", 12.0)),
        ("confirm_hide", None),
    ]


class _DummySpeaker:
    def wait_idle(self) -> None:
        pass

    def interrupt(self) -> None:
        pass


def test_run_hud_loop_processes_unified_turn_queue() -> None:
    turn_q: queue.Queue[tuple[str, str]] = queue.Queue()
    stop_ev = threading.Event()
    heard: list[str] = []

    class FakeSpeech:
        def __init__(self) -> None:
            self._sent = False

        def listen_text(self) -> str:
            if not self._sent:
                self._sent = True
                return "voice hello"
            time.sleep(0.05)
            return ""

    class FakeBrain:
        def think(self, history: list[dict[str, str]], text: str) -> str:
            heard.append(text)
            history.append({"role": "user", "content": text})
            return "ok"

    class FakeHud:
        def exec_loop(self) -> int:
            turn_q.put(("text", "typed hello"))
            deadline = time.monotonic() + 2.0
            while len(heard) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            return 0

    run_hud_loop(
        hud=FakeHud(), turn_queue=turn_q, stop_requested=stop_ev,
        speech_input=FakeSpeech(), brain=FakeBrain(), speaker=_DummySpeaker(), history=[],
    )
    assert set(heard) == {"voice hello", "typed hello"}


def test_hud_exec_loop_exits_cleanly_on_sigint() -> None:
    hud = BeyondHud(enabled=True, title="Beyond")
    hud.start()
    assert hud._widget is not None
    prev_handler = signal.getsignal(signal.SIGINT)
    QTimer.singleShot(35, lambda: signal.raise_signal(signal.SIGINT))
    rc = hud.exec_loop()
    assert rc == 0
    assert not hud._widget.waveform._timer.isActive()
    assert signal.getsignal(signal.SIGINT) is prev_handler


def test_hud_drag_moves_window() -> None:
    hud = BeyondHud(enabled=True, title="Beyond")
    hud.start()
    try:
        w = hud._widget
        assert w is not None
        assert w.testAttribute(Qt.WidgetAttribute.WA_StyledBackground) is True
        assert w.waveform.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents) is True
        assert w._state_label.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents) is True

        start_pos = w.pos()
        press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress, QPointF(20, 15),
            QPointF(start_pos.x() + 20, start_pos.y() + 15),
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        move = QMouseEvent(
            QMouseEvent.Type.MouseMove, QPointF(60, 45),
            QPointF(start_pos.x() + 60, start_pos.y() + 45),
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        release = QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease, QPointF(60, 45),
            QPointF(start_pos.x() + 60, start_pos.y() + 45),
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
        w.mousePressEvent(press)
        w.mouseMoveEvent(move)
        w.mouseReleaseEvent(release)
        assert w.pos() == QPoint(start_pos.x() + 40, start_pos.y() + 30)
    finally:
        hud.close()
        _pump_events()


def test_run_hud_loop_followup_window() -> None:
    turn_q: queue.Queue[tuple[str, str]] = queue.Queue()
    stop_ev = threading.Event()
    heard: list[str] = []
    events: list[str] = []

    class FakeSpeech:
        def __init__(self) -> None:
            self._main_calls = 0
            self._follow_calls = 0

        def listen_text(self) -> str:
            self._main_calls += 1
            events.append(f"listen_text:{self._main_calls}")
            if self._main_calls == 1:
                return "first question"
            time.sleep(0.05)
            return ""

        def listen_followup(self) -> str:
            self._follow_calls += 1
            events.append(f"listen_followup:{self._follow_calls}")
            if self._follow_calls == 1:
                return "follow up question"
            return ""

    class FakeBrain:
        def think(self, history: list[dict[str, str]], text: str) -> str:
            events.append(f"think:{text}")
            heard.append(text)
            return "ok"

    class FakeHud:
        def exec_loop(self) -> int:
            deadline = time.monotonic() + 2.0
            while len(heard) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            deadline2 = time.monotonic() + 1.0
            while "listen_text:2" not in events and time.monotonic() < deadline2:
                time.sleep(0.02)
            return 0

    run_hud_loop(
        hud=FakeHud(), turn_queue=turn_q, stop_requested=stop_ev,
        speech_input=FakeSpeech(), brain=FakeBrain(), speaker=_DummySpeaker(), history=[],
    )
    assert heard == ["first question", "follow up question"]
    assert events.index("think:first question") < events.index("listen_followup:1")
    assert events.index("think:follow up question") < events.index("listen_followup:2")
    assert "listen_text:2" in events


def test_partial_stt_preview_updates_in_place_and_finalizes() -> None:
    bus = EventBus()
    hud = BeyondHud(enabled=True, title="Beyond")
    hud.start()
    try:
        attach_hud_events(bus, hud)
        drawer = hud._widget.drawer
        before = drawer._feed_layout.count()
        bus.publish(TurnToken(text="open", role="user", done=False))
        _pump_events()
        assert drawer._feed_layout.count() == before + 1
        assert drawer._active_user_label is not None
        assert drawer._active_user_label.text() == "open"

        bus.publish(TurnToken(text="open notepad", role="user", done=False))
        _pump_events()
        assert drawer._feed_layout.count() == before + 1
        assert drawer._active_user_label.text() == "open notepad"

        bus.publish(TurnToken(text="open notepad please", role="user", done=True))
        _pump_events()
        assert drawer._feed_layout.count() == before + 1
        assert drawer._active_user_label is None
        assert drawer._tabs.count() == 3
    finally:
        hud.close()
        _pump_events()
