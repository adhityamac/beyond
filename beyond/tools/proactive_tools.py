"""Ollama-compatible proactive assistant tool wrappers."""

from __future__ import annotations

from typing import Callable

from beyond.proactive import ProactiveEngine
from beyond.tools.meta import tool

__all__ = ["make_proactive_tools"]


def make_proactive_tools(
    engine: ProactiveEngine,
) -> tuple[Callable[[bool], str], Callable[[str], str], Callable[[], str]]:
    """Create proactive tool callables bound to a ``ProactiveEngine`` instance.

    Args:
        engine: Shared ``ProactiveEngine`` managing DND, process watches, and briefings.

    Returns:
        Tuple of ``(set_dnd, watch_process, briefing_now)``.
    """

    @tool(tier=1, group="proactive", timeout=10.0)
    def set_dnd(enabled: bool) -> str:
        """Enable or disable Do Not Disturb mode to suppress proactive alerts.

        Args:
            enabled: True to enable Do Not Disturb, False to return to idle.
        """
        return engine.set_dnd(enabled)

    @tool(tier=1, group="proactive", timeout=10.0)
    def watch_process(target: str) -> str:
        """Watch a running process by PID or name and alert when it finishes.

        Args:
            target: Process PID (e.g. "1234") or name substring (e.g. "ffmpeg").
        """
        return engine.watch_process(target)

    @tool(tier=1, group="proactive", timeout=10.0)
    def briefing_now() -> str:
        """Give an immediate spoken briefing of time, system status, and active timers."""
        return engine.build_briefing()

    return set_dnd, watch_process, briefing_now
