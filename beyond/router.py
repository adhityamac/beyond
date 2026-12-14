"""Lightweight keyword-based tool router capping tools per turn to <= 6."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import re

MAX_ROUTED_TOOLS = 6

_GROUP_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"\b(screen|display|monitor|see|look|what's on|read this|error on|active window)\b", re.I),
        ("inspect_screen", "get_active_window", "clipboard_read"),
    ),
    (
        re.compile(r"\b(window|snap|tile|focus|switch to|minimize|maximize|restore|close)\b", re.I),
        ("list_windows", "focus_window", "snap_window", "close_window", "get_active_window", "open_app"),
    ),
    (
        re.compile(r"\b(open|launch|start|app|notepad|chrome|edge|vscode|spotify|calculator|paint|explorer)\b", re.I),
        ("open_app", "open_path", "focus_window", "run_routine", "search_web"),
    ),
    (
        re.compile(r"\b(timer|alarm|remind|countdown|minute|minutes|second|seconds|hour|hours)\b", re.I),
        ("set_timer", "list_timers", "cancel_timer", "briefing_now"),
    ),
    (
        re.compile(r"\b(volume|mute|unmute|louder|quieter|sound|audio|music|song|play|pause|next|previous|brightness|dim|bright)\b", re.I),
        ("volume_control", "media_control", "brightness_control", "open_app"),
    ),
    (
        re.compile(r"\b(battery|cpu|ram|memory usage|network|wifi|status|lock|sleep|restart|shutdown|power|dnd|do not disturb|watch|briefing)\b", re.I),
        ("system_status", "system_power", "set_dnd", "watch_process", "briefing_now"),
    ),
    (
        re.compile(r"\b(file|folder|directory|move|rename|delete|remove|note|write|desktop|documents|downloads|find)\b", re.I),
        ("find_file", "open_path", "create_folder", "move_file", "write_note", "delete_file"),
    ),
    (
        re.compile(r"\b(remember|recall|forget|memory|notes|knowledge|index|yesterday|earlier|talked about)\b", re.I),
        ("remember", "recall", "forget", "search_notes", "recall_conversations", "index_knowledge"),
    ),
    (
        re.compile(r"\b(search|google|web|url|http|https|webpage|website|page|fetch|clipboard|copy|paste)\b", re.I),
        ("search_web", "fetch_webpage", "clipboard_read", "clipboard_write"),
    ),
    (
        re.compile(r"\b(routine|focus mode|macro|routines)\b", re.I),
        ("list_routines", "run_routine", "open_app", "volume_control"),
    ),
)

_FALLBACK_ORDER: tuple[str, ...] = (
    "open_app",
    "search_web",
    "set_timer",
    "system_status",
    "remember",
    "recall",
)


def select_tools(
    user_text: str,
    tools: Mapping[str, Callable[..., object]],
    max_tools: int = MAX_ROUTED_TOOLS,
) -> list[Callable[..., object]]:
    """Select at most ``max_tools`` relevant tools for ``user_text``."""
    if not tools or max_tools <= 0:
        return []
    if len(tools) <= max_tools:
        return list(tools.values())

    selected: list[Callable[..., object]] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if len(selected) >= max_tools or name in seen:
            return
        fn = tools.get(name)
        if fn is not None:
            seen.add(name)
            selected.append(fn)

    for pattern, candidates in _GROUP_RULES:
        if pattern.search(user_text):
            for name in candidates:
                _add(name)
                if len(selected) >= max_tools:
                    return selected

    for name in _FALLBACK_ORDER:
        _add(name)
        if len(selected) >= max_tools:
            return selected

    for name in tools:
        _add(name)
        if len(selected) >= max_tools:
            break
    return selected
