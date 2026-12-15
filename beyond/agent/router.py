"""Keyword and metadata-aware tool router capping routed tools per turn."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import re
from typing import Any

from beyond.tools.meta import get_tool_meta

MAX_ROUTED_TOOLS = 6


@dataclass(frozen=True, slots=True)
class _GroupRule:
    groups: frozenset[str]
    pattern: re.Pattern[str]
    candidates: tuple[str, ...]


_GROUP_RULES: tuple[_GroupRule, ...] = (
    _GroupRule(
        groups=frozenset({"vision"}),
        pattern=re.compile(
            r"\b(screen|display|monitor|see|look|what's on|read this|error on|active window)\b",
            re.I,
        ),
        candidates=("inspect_screen", "get_active_window", "clipboard_read"),
    ),
    _GroupRule(
        groups=frozenset({"windows"}),
        pattern=re.compile(
            r"\b(window|windows|running|snap|tile|focus|switch to|minimize|maximize|restore|close)\b",
            re.I,
        ),
        candidates=(
            "list_windows",
            "focus_window",
            "snap_window",
            "close_window",
            "get_active_window",
            "open_app",
        ),
    ),
    _GroupRule(
        groups=frozenset({"windows"}),
        pattern=re.compile(
            r"\b(ui|uia|control|controls|button|checkbox|textbox|text box|text field|menu|dialog|click|press|type in|type into|inspect window|ui_inspect_window|ui_click_control|ui_type_control)\b",
            re.I,
        ),
        candidates=(
            "ui_inspect_window",
            "ui_click_control",
            "ui_type_control",
            "list_windows",
            "focus_window",
            "get_active_window",
        ),
    ),
    _GroupRule(
        groups=frozenset({"apps"}),
        pattern=re.compile(
            r"\b(open|launch|start|app|apps|notepad|chrome|edge|brave|vscode|spotify|calculator|paint|explorer)\b",
            re.I,
        ),
        candidates=("open_app", "list_windows", "open_path", "focus_window", "search_web"),
    ),
    _GroupRule(
        groups=frozenset({"timers"}),
        pattern=re.compile(
            r"\b(timer|alarm|remind|countdown|minute|minutes|second|seconds|hour|hours)\b",
            re.I,
        ),
        candidates=("set_timer", "list_timers", "cancel_timer", "briefing_now"),
    ),
    _GroupRule(
        groups=frozenset({"system"}),
        pattern=re.compile(
            r"\b(volume|mute|unmute|louder|quieter|sound|audio|music|song|play|pause|next|previous|spotify|brightness|dim|bright)\b",
            re.I,
        ),
        candidates=("volume_control", "media_control", "play_spotify", "brightness_control", "open_app"),
    ),
    _GroupRule(
        groups=frozenset({"system", "proactive"}),
        pattern=re.compile(
            r"\b(battery|cpu|ram|memory usage|network|wifi|status|lock|sleep|restart|shutdown|power|dnd|do not disturb|watch|briefing)\b",
            re.I,
        ),
        candidates=("system_status", "system_power", "set_dnd", "watch_process", "briefing_now"),
    ),
    _GroupRule(
        groups=frozenset({"files"}),
        pattern=re.compile(
            r"\b(file|folder|directory|move|rename|delete|remove|note|write|desktop|documents|downloads|find)\b",
            re.I,
        ),
        candidates=(
            "find_file",
            "open_path",
            "create_folder",
            "move_file",
            "write_note",
            "delete_file",
        ),
    ),
    _GroupRule(
        groups=frozenset({"memory", "knowledge"}),
        pattern=re.compile(
            r"\b(remember|recall|forget|memory|notes|knowledge|index|yesterday|earlier|talked about)\b",
            re.I,
        ),
        candidates=(
            "remember",
            "recall",
            "forget",
            "search_notes",
            "recall_conversations",
            "index_knowledge",
        ),
    ),
    _GroupRule(
        groups=frozenset({"web", "clipboard"}),
        pattern=re.compile(
            r"\b(search|google|web|url|http|https|webpage|website|page|fetch|clipboard|copy|paste)\b",
            re.I,
        ),
        candidates=("search_web", "fetch_webpage", "browser_axtree", "clipboard_read", "clipboard_write"),
    ),
    _GroupRule(
        groups=frozenset({"routines"}),
        pattern=re.compile(r"\b(routine|focus mode|macro|routines)\b", re.I),
        candidates=("list_routines", "run_routine", "open_app", "volume_control"),
    ),
    _GroupRule(
        groups=frozenset({"jobs"}),
        pattern=re.compile(
            r"\b(job|jobs|background job|background task|pytest|unittest|start_job|list_jobs|cancel_job)\b",
            re.I,
        ),
        candidates=("start_job", "list_jobs", "cancel_job"),
    ),
)


def _index_by_meta_group(tools: Mapping[str, Callable[..., Any]]) -> dict[str, list[str]]:
    """Group tool names by their ``@tool`` metadata group (lowercased)."""
    grouped: dict[str, list[str]] = {}
    for name, fn in tools.items():
        meta = get_tool_meta(fn)
        if meta is not None:
            grouped.setdefault(meta.group.lower(), []).append(name)
    return grouped


def select_tools(
    user_text: str,
    tools: Mapping[str, Callable[..., Any]],
    max_tools: int = MAX_ROUTED_TOOLS,
) -> list[Callable[..., Any]]:
    """Select at most ``max_tools`` relevant tools for ``user_text``, or ``[]`` for pure chat.

    Multi-intent queries are interleaved round-robin across matched groups so
    early groups do not starve later ones within the ``max_tools`` cap.
    """
    if not user_text or not user_text.strip() or not tools or max_tools <= 0:
        return []

    by_meta_group = _index_by_meta_group(tools)
    matched_buckets: list[list[str]] = []
    matched_groups: set[str] = set()

    for rule in _GROUP_RULES:
        if not rule.pattern.search(user_text):
            continue
        bucket: list[str] = [name for name in rule.candidates if name in tools]
        for grp in sorted(rule.groups):
            matched_groups.add(grp)
            for name in by_meta_group.get(grp, ()):
                if name not in bucket:
                    bucket.append(name)
        if bucket:
            matched_buckets.append(bucket)

    for grp, names in by_meta_group.items():
        if grp in matched_groups:
            continue
        if re.search(rf"\b{re.escape(grp)}\b", user_text, re.I):
            matched_buckets.append(list(names))

    if not matched_buckets:
        return []

    selected: list[Callable[..., Any]] = []
    seen: set[str] = set()
    max_len = max(len(b) for b in matched_buckets)
    for idx in range(max_len):
        for bucket in matched_buckets:
            if idx >= len(bucket):
                continue
            name = bucket[idx]
            if name in seen:
                continue
            fn = tools.get(name)
            if fn is not None:
                seen.add(name)
                selected.append(fn)
                if len(selected) >= max_tools:
                    return selected

    return selected
