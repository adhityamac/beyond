"""Tool registry assembly for Beyond."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Sequence

from beyond.timers import TimerManager
from beyond.tools.apps import make_app_tools
from beyond.tools.clipboard import clipboard_read, clipboard_write
from beyond.tools.system import (
    brightness_control,
    media_control,
    system_power,
    system_status,
    volume_control,
)
from beyond.tools.timer_tools import make_timer_tools


def build_tool_registry(
    apps: Mapping[str, str],
    allowed_dirs: Sequence[Path],
    timer_manager: TimerManager,
    memory_tools: Sequence[Callable] = (),
) -> dict[str, Callable]:
    """Assemble the complete tool dictionary keyed by function name.

    Args:
        apps: Whitelisted application command mapping.
        allowed_dirs: Sandboxed directories for file discovery and opening.
        timer_manager: Shared background timer manager.
        memory_tools: Optional sequence of memory tool callables (e.g. remember, recall, forget).

    Returns:
        Mapping of ``{tool_name: callable}`` suitable for Ollama tool calling.
    """
    app_tools = make_app_tools(apps=apps, allowed_dirs=allowed_dirs)
    timer_tools = make_timer_tools(timer_manager)

    all_tools: list[Callable] = [
        *app_tools,
        clipboard_read,
        clipboard_write,
        system_status,
        volume_control,
        media_control,
        brightness_control,
        system_power,
        *timer_tools,
        *memory_tools,
    ]
    return {fn.__name__: fn for fn in all_tools}
