"""Unit tests for beyond.agent.guard."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import pytest

from beyond.agent.guard import ExecutionGuard, GuardDecision


class FakeClock:
    """Deterministic monotonic clock for testing wall-clock timeouts."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_guard_decision_is_frozen_and_slotted() -> None:
    """GuardDecision is immutable and uses slots."""
    decision = GuardDecision(allowed=True, reason="ok")
    assert decision.allowed is True
    assert decision.reason == "ok"
    assert not hasattr(decision, "__dict__")
    with pytest.raises(FrozenInstanceError):
        decision.allowed = False  # type: ignore[misc]


def test_check_round_enforces_max_rounds() -> None:
    """Rounds below max_rounds are allowed; round_index >= max_rounds is denied."""
    clock = FakeClock()
    guard = ExecutionGuard(max_rounds=3, clock=clock)

    assert guard.check_round(0).allowed is True
    assert guard.check_round(1).allowed is True
    assert guard.check_round(2).allowed is True

    denied = guard.check_round(3)
    assert denied.allowed is False
    assert "max rounds" in denied.reason


def test_check_tool_call_detects_repeat_loops() -> None:
    """Identical normalized tool calls are denied once count exceeds max_repeats."""
    clock = FakeClock()
    guard = ExecutionGuard(max_repeats=2, clock=clock)

    assert guard.check_tool_call("read_file", {"path": "a.txt", "line": 1}).allowed is True
    # Key order differs, but normalized JSON matches.
    assert guard.check_tool_call("read_file", {"line": 1, "path": "a.txt"}).allowed is True

    denied = guard.check_tool_call("read_file", {"path": "a.txt", "line": 1})
    assert denied.allowed is False
    assert "read_file" in denied.reason

    # Different args or different tool name are tracked independently.
    assert guard.check_tool_call("read_file", {"path": "b.txt"}).allowed is True
    assert guard.check_tool_call("write_file", {"path": "a.txt", "line": 1}).allowed is True


def test_check_tool_call_handles_none_and_empty_args_equivalently() -> None:
    """None and {} normalize identically."""
    clock = FakeClock()
    guard = ExecutionGuard(max_repeats=1, clock=clock)

    assert guard.check_tool_call("ping", None).allowed is True
    denied = guard.check_tool_call("ping", {})
    assert denied.allowed is False


def test_wall_clock_timeout_in_round_and_tool_call() -> None:
    """Exceeding max_wall_seconds denies both check_round and check_tool_call."""
    clock = FakeClock(initial=10.0)
    guard = ExecutionGuard(max_rounds=10, max_repeats=5, max_wall_seconds=5.0, clock=clock)

    clock.advance(5.0)
    assert guard.check_round(0).allowed is True
    assert guard.check_tool_call("ping").allowed is True

    clock.advance(0.01)
    round_decision = guard.check_round(1)
    assert round_decision.allowed is False
    assert "wall-clock" in round_decision.reason

    tool_decision = guard.check_tool_call("other_tool")
    assert tool_decision.allowed is False
    assert "wall-clock" in tool_decision.reason


def test_begin_turn_resets_history_and_clock() -> None:
    """begin_turn clears call history, round counter, and resets start timestamp."""
    clock = FakeClock(initial=50.0)
    guard = ExecutionGuard(max_rounds=2, max_repeats=1, max_wall_seconds=5.0, clock=clock)

    assert guard.check_round(0).allowed is True
    assert guard.check_tool_call("ping", {"x": 1}).allowed is True
    assert guard.check_tool_call("ping", {"x": 1}).allowed is False

    clock.advance(6.0)
    assert guard.check_round(1).allowed is False

    guard.begin_turn()
    assert guard.check_round(0).allowed is True
    assert guard.check_tool_call("ping", {"x": 1}).allowed is True
