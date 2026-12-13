"""Timer parsing and background timer management for Beyond."""

from __future__ import annotations

import datetime
import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

_UNIT_MULTIPLIERS: dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
}

_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_TOKEN_RE = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*([a-zA-Z]+)")
_SEPARATOR_RE = re.compile(r"^(?:[\s,]+|\s*\band\b\s*)*$", re.IGNORECASE)


def parse_duration(spec: str) -> float:
    """Parse a human duration string into positive seconds.

    Supports bare numbers (treated as seconds) and compound unit expressions
    such as ``"10s"``, ``"5 minutes"``, ``"1h 30m"``, and ``"1 hour and 15s"``.

    Args:
        spec: Duration specification string.

    Returns:
        Duration in seconds as a positive float.

    Raises:
        ValueError: If ``spec`` is empty, malformed, contains unknown units,
            or evaluates to zero or negative seconds.
    """
    if not isinstance(spec, str):
        raise ValueError("Duration must be a string.")

    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Duration cannot be empty.")

    if _NUMBER_RE.fullmatch(cleaned):
        seconds = float(cleaned)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Duration must be positive, got {spec!r}.")
        return seconds

    total = 0.0
    cursor = 0
    matched_any = False

    for match in _TOKEN_RE.finditer(cleaned):
        gap = cleaned[cursor:match.start()]
        if not _SEPARATOR_RE.fullmatch(gap):
            raise ValueError(f"Invalid duration syntax in {spec!r}.")

        value = float(match.group(1))
        unit = match.group(2).lower()
        multiplier = _UNIT_MULTIPLIERS.get(unit)
        if multiplier is None:
            raise ValueError(f"Unknown duration unit {match.group(2)!r} in {spec!r}.")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Duration components must be non-negative, got {spec!r}.")

        total += value * multiplier
        cursor = match.end()
        matched_any = True

    trailing = cleaned[cursor:]
    if not matched_any or not _SEPARATOR_RE.fullmatch(trailing):
        raise ValueError(f"Invalid duration syntax in {spec!r}.")

    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"Duration must be positive, got {spec!r}.")

    return total


@dataclass(slots=True)
class _TimerEntry:
    id: str
    label: str
    seconds: float
    deadline: float
    fires_at: str
    timer: threading.Timer


class TimerManager:
    """Thread-safe manager for daemon countdown timers."""

    def __init__(self, on_fire: Callable[[str], None] | None = None) -> None:
        self._on_fire = on_fire
        self._lock = threading.RLock()
        self._timers: dict[str, _TimerEntry] = {}
        self._next_seq = 0
        self._closed = False

    def add_timer(self, label: str, seconds: float) -> dict[str, Any]:
        """Schedule a new daemon timer and return its metadata.

        Args:
            label: Human-readable timer label.
            seconds: Positive delay in seconds.

        Returns:
            Dictionary with ``id``, ``label``, ``seconds``, and ``fires_at``.

        Raises:
            ValueError: If ``seconds`` is not a finite positive number.
            RuntimeError: If the manager has already been shut down.
        """
        delay = float(seconds)
        if not math.isfinite(delay) or delay <= 0:
            raise ValueError(f"Timer seconds must be positive, got {seconds!r}.")

        clean_label = (label or "").strip() or "timer"

        with self._lock:
            if self._closed:
                raise RuntimeError("TimerManager has been shut down.")
            self._next_seq += 1
            timer_id = f"t{self._next_seq}"
            deadline = time.monotonic() + delay
            fires_dt = datetime.datetime.now() + datetime.timedelta(seconds=delay)
            fires_at = fires_dt.isoformat(timespec="seconds")

            timer = threading.Timer(delay, self._handle_fire, args=(timer_id,))
            timer.daemon = True
            entry = _TimerEntry(
                id=timer_id,
                label=clean_label,
                seconds=delay,
                deadline=deadline,
                fires_at=fires_at,
                timer=timer,
            )
            self._timers[timer_id] = entry
            timer.start()

        return {
            "id": timer_id,
            "label": clean_label,
            "seconds": delay,
            "fires_at": fires_at,
        }

    def _handle_fire(self, timer_id: str) -> None:
        with self._lock:
            if self._closed:
                return
            entry = self._timers.pop(timer_id, None)
        if entry is None:
            return
        if self._on_fire is not None:
            try:
                self._on_fire(entry.label)
            except Exception:
                pass

    def list_timers(self) -> list[dict[str, Any]]:
        """Return active timers sorted by soonest expiration."""
        now = time.monotonic()
        with self._lock:
            entries = sorted(self._timers.values(), key=lambda e: e.deadline)
            return [
                {
                    "id": entry.id,
                    "label": entry.label,
                    "remaining_seconds": max(0.0, round(entry.deadline - now, 2)),
                    "fires_at": entry.fires_at,
                }
                for entry in entries
            ]

    def cancel_timer(self, timer_id_or_label: str) -> str:
        """Cancel an active timer by ID or label.

        Args:
            timer_id_or_label: Exact timer ID or (case-insensitive) timer label.

        Returns:
            Human-readable cancellation result message.
        """
        key = (timer_id_or_label or "").strip()
        if not key:
            return "Please specify a timer ID or label to cancel."

        key_lower = key.lower()
        target: _TimerEntry | None = None

        with self._lock:
            # 1. Exact ID match (case-insensitive)
            for entry in self._timers.values():
                if entry.id.lower() == key_lower:
                    target = entry
                    break

            # 2. Exact label match (case-insensitive)
            if target is None:
                for entry in self._timers.values():
                    if entry.label.lower() == key_lower:
                        target = entry
                        break

            # 3. Substring label match (case-insensitive)
            if target is None:
                for entry in self._timers.values():
                    if key_lower in entry.label.lower():
                        target = entry
                        break

            if target is not None:
                self._timers.pop(target.id, None)
                target.timer.cancel()

        if target is None:
            return f"No active timer matching '{timer_id_or_label}'."
        return f"Cancelled timer '{target.label}' ({target.id})."

    def shutdown(self) -> None:
        """Cancel all pending timers and prevent new timers from being added."""
        with self._lock:
            self._closed = True
            entries = list(self._timers.values())
            self._timers.clear()
        for entry in entries:
            entry.timer.cancel()
