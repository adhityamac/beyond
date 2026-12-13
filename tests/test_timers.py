"""Unit tests for beyond.timers and beyond.tools.timer_tools."""

from __future__ import annotations

import threading

import pytest

from beyond.timers import TimerManager, parse_duration
from beyond.tools.timer_tools import make_timer_tools


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("45", 45.0),
        ("1.5", 1.5),
        ("10s", 10.0),
        ("10 seconds", 10.0),
        ("5 minutes", 300.0),
        ("1h 30m", 5400.0),
        ("1h30m15s", 5415.0),
        ("1 hour and 30 minutes", 5400.0),
        ("2 hrs, 5 mins", 7500.0),
        ("1d", 86400.0),
    ],
)
def test_parse_duration_valid(spec: str, expected: float) -> None:
    assert parse_duration(spec) == pytest.approx(expected)


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "   ",
        "0",
        "0s",
        "-5",
        "-5s",
        "1h -30m",
        "abc",
        "10x",
        "5m extra",
        "nan",
        "inf",
    ],
)
def test_parse_duration_invalid_raises(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(spec)


def test_timer_manager_add_list_and_fire() -> None:
    fired: list[str] = []
    event = threading.Event()

    def on_fire(label: str) -> None:
        fired.append(label)
        event.set()

    manager = TimerManager(on_fire=on_fire)
    try:
        info = manager.add_timer("tea", 0.05)
        assert info["id"] == "t1"
        assert info["label"] == "tea"
        assert info["seconds"] == 0.05
        assert "fires_at" in info

        active = manager.list_timers()
        assert len(active) == 1
        assert active[0]["id"] == "t1"
        assert active[0]["label"] == "tea"
        assert active[0]["remaining_seconds"] >= 0.0
        assert active[0]["fires_at"] == info["fires_at"]

        assert event.wait(timeout=2.0)
        assert fired == ["tea"]
        assert manager.list_timers() == []
    finally:
        manager.shutdown()


def test_timer_manager_cancel_by_id_and_label() -> None:
    fired: list[str] = []
    manager = TimerManager(on_fire=fired.append)
    try:
        t1 = manager.add_timer("Pasta", 10.0)
        t2 = manager.add_timer("Laundry Cycle", 20.0)

        res1 = manager.cancel_timer(t1["id"])
        assert "Pasta" in res1
        assert len(manager.list_timers()) == 1

        res2 = manager.cancel_timer("laundry")
        assert "Laundry Cycle" in res2
        assert manager.list_timers() == []

        res_missing = manager.cancel_timer("nonexistent")
        assert "No active timer" in res_missing
        assert fired == []
    finally:
        manager.shutdown()


def test_timer_manager_shutdown_prevents_firing_and_adds() -> None:
    fired: list[str] = []
    manager = TimerManager(on_fire=fired.append)
    manager.add_timer("soon", 0.5)
    manager.shutdown()

    assert manager.list_timers() == []
    assert fired == []
    with pytest.raises(RuntimeError):
        manager.add_timer("late", 1.0)


def test_timer_manager_rejects_non_positive_seconds() -> None:
    manager = TimerManager()
    try:
        with pytest.raises(ValueError):
            manager.add_timer("bad", 0)
        with pytest.raises(ValueError):
            manager.add_timer("bad", -3.0)
    finally:
        manager.shutdown()


def test_make_timer_tools_lifecycle() -> None:
    manager = TimerManager()
    try:
        set_timer, list_timers, cancel_timer = make_timer_tools(manager)
        assert set_timer.__doc__
        assert list_timers.__doc__
        assert cancel_timer.__doc__

        assert "No active timers" in list_timers()

        created = set_timer("5 minutes", "pasta")
        assert "pasta" in created
        assert "t1" in created

        listed = list_timers()
        assert "pasta" in listed
        assert "t1" in listed

        bad = set_timer("invalid")
        assert "Could not set timer" in bad

        cancelled = cancel_timer("pasta")
        assert "Cancelled" in cancelled
        assert "No active timers" in list_timers()
    finally:
        manager.shutdown()
