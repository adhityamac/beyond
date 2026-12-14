"""Execution guardrails for the agent loop."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import time
from typing import Any


@dataclass(frozen=True, slots=True)
class GuardDecision:
    """Result of an execution guard check."""

    allowed: bool
    reason: str


class ExecutionGuard:
    """Enforces per-turn round caps, repeat-call loop detection, and wall-clock limits."""

    def __init__(
        self,
        max_rounds: int = 10,
        max_repeats: int = 2,
        max_wall_seconds: float = 45.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize guard limits and clock source."""
        self._max_rounds = max_rounds
        self._max_repeats = max_repeats
        self._max_wall_seconds = max_wall_seconds
        self._clock = clock
        self._round_count = 0
        self._call_counts: dict[tuple[str, str], int] = {}
        self._start_time = 0.0
        self.begin_turn()

    def begin_turn(self) -> None:
        """Reset round counter, call history, and start timestamp for a new turn."""
        self._round_count = 0
        self._call_counts.clear()
        self._start_time = self._clock()

    def _elapsed_seconds(self) -> float:
        """Return elapsed wall-clock seconds since the current turn began."""
        return self._clock() - self._start_time

    def check_round(self, round_index: int) -> GuardDecision:
        """Verify that the round index and elapsed wall time are within limits."""
        if round_index >= self._max_rounds:
            return GuardDecision(
                allowed=False,
                reason=f"max rounds exceeded ({round_index} >= {self._max_rounds})",
            )
        elapsed = self._elapsed_seconds()
        if elapsed > self._max_wall_seconds:
            return GuardDecision(
                allowed=False,
                reason=(
                    f"wall-clock timeout exceeded "
                    f"({elapsed:.2f}s > {self._max_wall_seconds:.2f}s)"
                ),
            )
        self._round_count = max(self._round_count, round_index + 1)
        return GuardDecision(allowed=True, reason="ok")

    def check_tool_call(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
    ) -> GuardDecision:
        """Verify that a tool call does not exceed repeat limits or wall-clock timeout."""
        elapsed = self._elapsed_seconds()
        if elapsed > self._max_wall_seconds:
            return GuardDecision(
                allowed=False,
                reason=(
                    f"wall-clock timeout exceeded "
                    f"({elapsed:.2f}s > {self._max_wall_seconds:.2f}s)"
                ),
            )
        normalized_args = json.dumps(args or {}, sort_keys=True, default=str)
        key = (tool_name, normalized_args)
        count = self._call_counts.get(key, 0) + 1
        self._call_counts[key] = count
        if count > self._max_repeats:
            return GuardDecision(
                allowed=False,
                reason=(
                    f"repeat-call loop detected for {tool_name} "
                    f"({count} > {self._max_repeats})"
                ),
            )
        return GuardDecision(allowed=True, reason="ok")
