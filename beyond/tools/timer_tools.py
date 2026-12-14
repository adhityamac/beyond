"""Ollama-compatible timer tool wrappers backed by TimerManager."""

from __future__ import annotations

from typing import Callable

from beyond.timers import TimerManager, parse_duration
from beyond.tools.meta import tool


def make_timer_tools(
    manager: TimerManager,
) -> tuple[Callable[[str, str], str], Callable[[], str], Callable[[str], str]]:
    """Create timer tool callables bound to a ``TimerManager`` instance.

    Args:
        manager: Shared ``TimerManager`` that owns active background timers.

    Returns:
        Tuple of ``(set_timer, list_timers, cancel_timer)``.
    """

    @tool(tier=1, group="timers", timeout=10.0)
    def set_timer(duration: str, label: str = "timer") -> str:
        """Set a countdown timer that alerts the user when it finishes.

        Args:
            duration: How long to wait, for example "10s", "5 minutes", or "1h 30m".
            label: Short name for the timer, for example "pasta" or "laundry".
        """
        try:
            seconds = parse_duration(duration)
            entry = manager.add_timer(label=label, seconds=seconds)
        except (ValueError, RuntimeError) as exc:
            return f"Could not set timer: {exc}"
        return (
            f"Timer '{entry['label']}' set for {duration.strip()} "
            f"(id {entry['id']}, fires at {entry['fires_at']})."
        )

    @tool(tier=0, group="timers", timeout=10.0)
    def list_timers() -> str:
        """List all active countdown timers with their remaining time."""
        timers = manager.list_timers()
        if not timers:
            return "No active timers."
        items = [
            f"{t['label']} (id {t['id']}, {t['remaining_seconds']:.0f}s remaining, fires at {t['fires_at']})"
            for t in timers
        ]
        return "Active timers: " + "; ".join(items) + "."

    @tool(tier=1, group="timers", timeout=10.0)
    def cancel_timer(timer_id_or_label: str) -> str:
        """Cancel an active countdown timer by its ID or label.

        Args:
            timer_id_or_label: Timer ID (e.g. "t1") or label (e.g. "pasta").
        """
        return manager.cancel_timer(timer_id_or_label)

    return set_timer, list_timers, cancel_timer
