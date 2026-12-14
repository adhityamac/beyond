"""Unit tests for beyond.proactive and beyond.tools.proactive_tools."""

from __future__ import annotations

import datetime
import threading
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import pytest

from beyond.proactive import ProactiveEngine
from beyond.tools.proactive_tools import make_proactive_tools


class _Clock:
    """Deterministic controllable clock for tests."""

    def __init__(self, initial: datetime.datetime | None = None) -> None:
        self.now = initial or datetime.datetime(2026, 6, 1, 8, 0, 0)

    def __call__(self) -> datetime.datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += datetime.timedelta(**kwargs)


def _ok_metrics() -> dict[str, object]:
    return {
        "cpu_percent": 15.0,
        "ram_percent": 45.0,
        "battery_percent": 80.0,
        "battery_plugged": True,
    }


def test_dnd_state_and_alert_suppression() -> None:
    states: list[str] = []
    alerts: list[str] = []
    clock = _Clock(datetime.datetime(2026, 6, 1, 8, 0, 0))

    engine = ProactiveEngine(
        on_alert=alerts.append,
        on_state=states.append,
        metrics_fn=lambda: {
            "cpu_percent": 20.0,
            "ram_percent": 95.0,
            "battery_percent": 10.0,
            "battery_plugged": False,
        },
        briefing_times=("08:00",),
        now_fn=clock,
    )

    assert engine.dnd is False
    assert "enabled" in engine.set_dnd(True).lower()
    assert engine.dnd is True
    assert states == ["dnd"]

    # Alerts should be suppressed while DND is active.
    assert engine.check_once() == []
    assert alerts == []

    # Disabling DND emits idle and does not replay suppressed briefing from 08:00.
    assert "disabled" in engine.set_dnd(False).lower()
    assert engine.dnd is False
    assert states == ["dnd", "idle"]

    # Same minute 08:00 should not replay suppressed briefing, though active conditions alert.
    dispatched = engine.check_once()
    assert len(dispatched) == 2
    assert any("battery" in msg.lower() for msg in dispatched)
    assert any("memory" in msg.lower() for msg in dispatched)
    assert not any("It is 08:00" in msg for msg in dispatched)


def test_low_battery_only_when_unplugged_and_respects_cooldown() -> None:
    alerts: list[str] = []
    clock = _Clock()
    metrics = {
        "cpu_percent": 10.0,
        "ram_percent": 40.0,
        "battery_percent": 15.0,
        "battery_plugged": True,
    }

    engine = ProactiveEngine(
        on_alert=alerts.append,
        metrics_fn=lambda: dict(metrics),
        low_battery_threshold=20,
        cooldown_seconds=900.0,
        now_fn=clock,
    )

    # Plugged in -> no alert even at 15%
    assert engine.check_once() == []
    assert alerts == []

    # Unplugged -> fires once
    metrics["battery_plugged"] = False
    first = engine.check_once()
    assert len(first) == 1
    assert "15%" in first[0]

    # Within cooldown -> suppressed
    clock.advance(seconds=300)
    assert engine.check_once() == []

    # Past cooldown -> fires again
    clock.advance(seconds=600)
    second = engine.check_once()
    assert len(second) == 1
    assert len(alerts) == 2


def test_high_ram_respects_cooldown() -> None:
    alerts: list[str] = []
    clock = _Clock()
    metrics = {
        "cpu_percent": 10.0,
        "ram_percent": 92.0,
        "battery_percent": None,
        "battery_plugged": None,
    }

    engine = ProactiveEngine(
        on_alert=alerts.append,
        metrics_fn=lambda: dict(metrics),
        high_ram_threshold=90,
        cooldown_seconds=600.0,
        now_fn=clock,
    )

    first = engine.check_once()
    assert len(first) == 1
    assert "92%" in first[0]

    clock.advance(seconds=599)
    assert engine.check_once() == []

    clock.advance(seconds=1)
    second = engine.check_once()
    assert len(second) == 1
    assert len(alerts) == 2


def test_watch_process_by_pid_and_exit_alert() -> None:
    alerts: list[str] = []
    engine = ProactiveEngine(on_alert=alerts.append, metrics_fn=_ok_metrics)

    assert "specify" in engine.watch_process("  ").lower()

    running = {1234}

    class _FakeProcess:
        def __init__(self, pid: int) -> None:
            if pid not in running:
                raise psutil.NoSuchProcess(pid)

        def is_running(self) -> bool:
            return True

        def status(self) -> str:
            return psutil.STATUS_RUNNING

    with (
        patch("beyond.proactive.psutil.pid_exists", side_effect=lambda p: p in running),
        patch("beyond.proactive.psutil.Process", side_effect=_FakeProcess),
    ):
        assert "no running process" in engine.watch_process("9999").lower()
        res = engine.watch_process("1234")
        assert "Watching '1234'" in res

        # Still running
        assert engine.check_once() == []

        # Process exits
        running.remove(1234)
        dispatched = engine.check_once()
        assert dispatched == ["1234 has finished."]
        assert alerts == ["1234 has finished."]

        # Should not alert again
        assert engine.check_once() == []


def test_watch_process_by_name_waits_for_all_matching_pids() -> None:
    alerts: list[str] = []
    engine = ProactiveEngine(on_alert=alerts.append, metrics_fn=_ok_metrics)

    running = {101, 102}
    fake_procs = [
        SimpleNamespace(info={"pid": 101, "name": "ffmpeg.exe"}),
        SimpleNamespace(info={"pid": 102, "name": "ffmpeg.exe"}),
        SimpleNamespace(info={"pid": 200, "name": "explorer.exe"}),
    ]

    class _FakeProcess:
        def __init__(self, pid: int) -> None:
            if pid not in running:
                raise psutil.NoSuchProcess(pid)

        def is_running(self) -> bool:
            return True

        def status(self) -> str:
            return psutil.STATUS_RUNNING

    with (
        patch("beyond.proactive.psutil.process_iter", return_value=fake_procs),
        patch("beyond.proactive.psutil.pid_exists", side_effect=lambda p: p in running),
        patch("beyond.proactive.psutil.Process", side_effect=_FakeProcess),
    ):
        res = engine.watch_process("ffmpeg")
        assert "2 processes" in res

        # One exits, one still running -> no alert yet
        running.remove(101)
        assert engine.check_once() == []

        # Last one exits -> alert
        running.remove(102)
        assert engine.check_once() == ["ffmpeg has finished."]
        assert alerts == ["ffmpeg has finished."]


def test_build_briefing_and_scheduled_briefings() -> None:
    alerts: list[str] = []
    clock = _Clock(datetime.datetime(2026, 6, 1, 7, 59, 0))
    timers = [{"id": "t1", "label": "tea"}, {"id": "t2", "label": "laundry"}]

    engine = ProactiveEngine(
        on_alert=alerts.append,
        metrics_fn=lambda: {
            "cpu_percent": 22.4,
            "ram_percent": 61.2,
            "battery_percent": 75.0,
            "battery_plugged": False,
        },
        timers_fn=lambda: list(timers),
        briefing_times=("08:00",),
        now_fn=clock,
    )

    briefing = engine.build_briefing()
    assert "07:59" in briefing
    assert "CPU is at 22%" in briefing
    assert "RAM is at 61%" in briefing
    assert "battery is at 75% (on battery)" in briefing
    assert "2 active timers" in briefing

    # 07:59 -> not scheduled
    assert engine.check_once() == []

    # 08:00 -> fires once
    clock.advance(minutes=1)
    first = engine.check_once()
    assert len(first) == 1
    assert "It is 08:00." in first[0]

    # Same minute -> does not fire twice
    clock.advance(seconds=30)
    assert engine.check_once() == []

    # Next day 08:00 -> fires again
    clock.now = datetime.datetime(2026, 6, 2, 8, 0, 0)
    second = engine.check_once()
    assert len(second) == 1
    assert len(alerts) == 2


def test_busy_deferral_flushes_when_idle() -> None:
    alerts: list[str] = []
    busy = True
    clock = _Clock(datetime.datetime(2026, 6, 1, 8, 0, 0))

    engine = ProactiveEngine(
        on_alert=alerts.append,
        is_busy_fn=lambda: busy,
        metrics_fn=lambda: {
            "cpu_percent": 10.0,
            "ram_percent": 95.0,
            "battery_percent": 80.0,
            "battery_plugged": True,
        },
        briefing_times=("08:00",),
        now_fn=clock,
    )

    # Busy -> deferred, not emitted
    assert engine.check_once() == []
    assert alerts == []

    # Still busy 30s later -> still deferred, no duplicate RAM alert due to cooldown
    clock.advance(seconds=30)
    assert engine.check_once() == []
    assert alerts == []

    # Idle -> deferred alerts flush
    busy = False
    flushed = engine.check_once()
    assert len(flushed) == 2
    assert len(alerts) == 2
    assert any("It is 08:00." in msg for msg in flushed)
    assert any("memory usage is high" in msg.lower() for msg in flushed)


def test_start_and_stop_polling_thread() -> None:
    event = threading.Event()
    alerts: list[str] = []

    def on_alert(msg: str) -> None:
        alerts.append(msg)
        event.set()

    engine = ProactiveEngine(
        on_alert=on_alert,
        metrics_fn=lambda: {
            "cpu_percent": 10.0,
            "ram_percent": 96.0,
            "battery_percent": None,
            "battery_plugged": None,
        },
        poll_interval=0.05,
    )

    engine.start()
    engine.start()  # idempotent
    try:
        assert event.wait(timeout=1.5)
        assert len(alerts) >= 1
    finally:
        engine.stop()
        engine.stop()  # idempotent


def test_make_proactive_tools() -> None:
    states: list[str] = []
    engine = ProactiveEngine(
        on_state=states.append,
        metrics_fn=_ok_metrics,
        timers_fn=lambda: [{"id": "t1", "label": "focus"}],
        now_fn=lambda: datetime.datetime(2026, 6, 1, 9, 15, 0),
    )
    set_dnd, watch_process, briefing_now = make_proactive_tools(engine)

    assert "enabled" in set_dnd(True).lower()
    assert states == ["dnd"]
    assert "disabled" in set_dnd(False).lower()
    assert states == ["dnd", "idle"]

    briefing = briefing_now()
    assert "09:15" in briefing
    assert "1 active timer" in briefing

    with patch("beyond.proactive.psutil.process_iter", return_value=[]):
        assert "no running process" in watch_process("nonexistent_proc").lower()


def test_same_day_quiet_hours_and_explicit_briefing() -> None:
    alerts: list[str] = []
    clock = _Clock(datetime.datetime(2026, 6, 1, 8, 59, 0))
    engine = ProactiveEngine(
        on_alert=alerts.append,
        metrics_fn=lambda: {
            "cpu_percent": 15.0,
            "ram_percent": 95.0,
            "battery_percent": 80.0,
            "battery_plugged": True,
        },
        briefing_times=("10:00",),
        quiet_hours=("09:00", "12:00"),
        cooldown_seconds=0.0,
        now_fn=clock,
    )

    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 1, 8, 59, 0)) is False
    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 1, 9, 0, 0)) is True
    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 1, 10, 30, 0)) is True
    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 1, 11, 59, 59)) is True
    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 1, 12, 0, 0)) is False

    # 08:59 -> not quiet, alert fires
    assert len(engine.check_once()) == 1
    assert len(alerts) == 1

    # 10:00 -> quiet hours suppress both high RAM alert and scheduled briefing
    clock.now = datetime.datetime(2026, 6, 1, 10, 0, 0)
    assert engine.should_suppress_alert() is True
    assert engine.check_once() == []
    assert len(alerts) == 1

    # Explicit briefing_now() still works during quiet hours
    _, _, briefing_now = make_proactive_tools(engine)
    explicit = briefing_now()
    assert "It is 10:00." in explicit

    # 12:00 -> quiet hours ended, RAM alert fires, missed 10:00 briefing does not replay
    clock.now = datetime.datetime(2026, 6, 1, 12, 0, 0)
    assert engine.should_suppress_alert() is False
    dispatched = engine.check_once()
    assert len(dispatched) == 1
    assert "memory usage is high" in dispatched[0].lower()


def test_overnight_quiet_hours() -> None:
    alerts: list[str] = []
    clock = _Clock(datetime.datetime(2026, 6, 1, 22, 59, 0))
    engine = ProactiveEngine(
        on_alert=alerts.append,
        metrics_fn=lambda: {
            "cpu_percent": 15.0,
            "ram_percent": 95.0,
            "battery_percent": 80.0,
            "battery_plugged": True,
        },
        quiet_hours=("23:00", "07:00"),
        cooldown_seconds=0.0,
        now_fn=clock,
    )

    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 1, 22, 59, 0)) is False
    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 1, 23, 0, 0)) is True
    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 1, 23, 45, 0)) is True
    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 2, 0, 0, 0)) is True
    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 2, 6, 59, 59)) is True
    assert engine.is_quiet_hours(datetime.datetime(2026, 6, 2, 7, 0, 0)) is False

    # 23:30 -> suppressed
    clock.now = datetime.datetime(2026, 6, 1, 23, 30, 0)
    assert engine.check_once() == []

    # 03:00 -> suppressed
    clock.now = datetime.datetime(2026, 6, 2, 3, 0, 0)
    assert engine.check_once() == []

    # 07:00 -> allowed
    clock.now = datetime.datetime(2026, 6, 2, 7, 0, 0)
    dispatched = engine.check_once()
    assert len(dispatched) == 1
    assert len(alerts) == 1


def test_fullscreen_suppression() -> None:
    alerts: list[str] = []
    fullscreen = True
    clock = _Clock(datetime.datetime(2026, 6, 1, 14, 0, 0))
    engine = ProactiveEngine(
        on_alert=alerts.append,
        metrics_fn=lambda: {
            "cpu_percent": 10.0,
            "ram_percent": 94.0,
            "battery_percent": 80.0,
            "battery_plugged": True,
        },
        briefing_times=("14:00",),
        fullscreen_fn=lambda: fullscreen,
        now_fn=clock,
    )

    assert engine.should_suppress_alert() is True
    assert engine.check_once() == []
    assert alerts == []

    # Explicit briefing_now() still works while fullscreen
    _, _, briefing_now = make_proactive_tools(engine)
    assert "It is 14:00." in briefing_now()

    # Exit fullscreen -> alert fires
    fullscreen = False
    assert engine.should_suppress_alert() is False
    dispatched = engine.check_once()
    assert len(dispatched) == 1
    assert "memory usage is high" in dispatched[0].lower()

    # Faulty fullscreen_fn fails open (does not crash)
    def _boom() -> bool:
        raise RuntimeError("boom")

    faulty_engine = ProactiveEngine(metrics_fn=_ok_metrics, fullscreen_fn=_boom)
    assert faulty_engine.should_suppress_alert() is False
