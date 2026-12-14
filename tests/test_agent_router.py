"""Unit tests for beyond.agent.router."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from beyond.agent import MAX_ROUTED_TOOLS, select_tools
from beyond.tools.meta import tool


def _stub_tools() -> dict[str, Callable[..., Any]]:
    """Build a representative registry of stub tool callables."""
    names = [
        "open_app",
        "search_web",
        "find_file",
        "open_path",
        "create_folder",
        "move_file",
        "write_note",
        "delete_file",
        "clipboard_read",
        "clipboard_write",
        "system_status",
        "volume_control",
        "media_control",
        "brightness_control",
        "system_power",
        "fetch_webpage",
        "set_timer",
        "list_timers",
        "cancel_timer",
        "remember",
        "recall",
        "forget",
        "list_windows",
        "focus_window",
        "snap_window",
        "close_window",
        "get_active_window",
        "inspect_screen",
        "list_routines",
        "run_routine",
        "set_dnd",
        "watch_process",
        "briefing_now",
        "search_notes",
        "index_knowledge",
        "recall_conversations",
        "start_job",
        "list_jobs",
        "cancel_job",
        "ui_inspect_window",
        "ui_click_control",
        "ui_type_control",
    ]
    return {n: (lambda n=n: n) for n in names}


def test_pure_chat_returns_empty() -> None:
    """Pure chat, math, and empty inputs route zero tools."""
    tools = _stub_tools()
    assert select_tools("what is 2 plus 2", tools) == []
    assert select_tools("who are you", tools) == []
    assert select_tools("how are you doing today?", tools) == []
    assert select_tools("explain the theory of relativity", tools) == []
    assert select_tools("", tools) == []
    assert select_tools("   ", tools) == []


def test_single_intent_routing() -> None:
    """Single-intent prompts select the expected primary tool within the cap."""
    tools = _stub_tools()

    screen_tools = select_tools("what's on my screen right now?", tools)
    assert 1 <= len(screen_tools) <= MAX_ROUTED_TOOLS
    assert any(fn() == "inspect_screen" for fn in screen_tools)

    win_tools = select_tools("snap vscode left", tools)
    assert 1 <= len(win_tools) <= MAX_ROUTED_TOOLS
    assert any(fn() == "snap_window" for fn in win_tools)

    timer_tools = select_tools("set a timer for 5 minutes", tools)
    assert 1 <= len(timer_tools) <= MAX_ROUTED_TOOLS
    assert any(fn() == "set_timer" for fn in timer_tools)


def test_multi_intent_fair_round_robin() -> None:
    """Multi-intent queries include top tools from each matched group."""
    tools = _stub_tools()

    routed = select_tools("open notepad and set a 5 minute timer", tools)
    names = {fn() for fn in routed}
    assert len(routed) <= MAX_ROUTED_TOOLS
    assert "open_app" in names
    assert "set_timer" in names

    # Even when an earlier matched group has 6 candidates, later groups are not starved.
    routed_win_timer = select_tools("close the window and set a 5 minute timer", tools)
    win_timer_names = {fn() for fn in routed_win_timer}
    assert len(routed_win_timer) <= MAX_ROUTED_TOOLS
    assert "list_windows" in win_timer_names
    assert "set_timer" in win_timer_names


def test_tool_meta_group_fallback() -> None:
    """Custom @tool callables are matched via get_tool_meta(fn).group."""
    tools = _stub_tools()

    @tool(tier=0, group="apps")
    def custom_app_launcher() -> str:
        return "custom_app_launcher"

    @tool(tier=0, group="weather")
    def get_forecast() -> str:
        return "get_forecast"

    tools["custom_app_launcher"] = custom_app_launcher
    tools["get_forecast"] = get_forecast

    app_routed = select_tools("open my app", tools)
    assert any(fn() == "custom_app_launcher" for fn in app_routed)

    weather_routed = select_tools("check the weather today", tools)
    assert [fn() for fn in weather_routed] == ["get_forecast"]


def test_max_tools_cap_and_edge_cases() -> None:
    """Output never exceeds max_tools and handles empty/zero inputs safely."""
    tools = _stub_tools()

    many = select_tools(
        "open notepad, snap window, set a timer, mute volume, check battery, find file, search web",
        tools,
    )
    assert MAX_ROUTED_TOOLS == 6
    assert len(many) == MAX_ROUTED_TOOLS

    capped_two = select_tools("open notepad and set a 5 minute timer", tools, max_tools=2)
    assert len(capped_two) == 2
    assert {fn() for fn in capped_two} == {"open_app", "set_timer"}

    assert select_tools("open notepad", tools, max_tools=0) == []
    assert select_tools("open notepad", {}) == []


def test_job_and_uia_intent_routing() -> None:
    """Job and Windows/UIA intents route cleanly within MAX_ROUTED_TOOLS."""
    tools = _stub_tools()

    job_tools = select_tools("start a background job with pytest", tools)
    assert 1 <= len(job_tools) <= MAX_ROUTED_TOOLS
    assert {"start_job", "list_jobs", "cancel_job"}.issubset({fn() for fn in job_tools})

    list_job_tools = select_tools("list running jobs", tools)
    assert 1 <= len(list_job_tools) <= MAX_ROUTED_TOOLS
    assert any(fn() == "list_jobs" for fn in list_job_tools)

    uia_inspect = select_tools("inspect window controls in notepad", tools)
    assert 1 <= len(uia_inspect) <= MAX_ROUTED_TOOLS
    assert any(fn() == "ui_inspect_window" for fn in uia_inspect)

    uia_click = select_tools("click the Save button", tools)
    assert 1 <= len(uia_click) <= MAX_ROUTED_TOOLS
    assert any(fn() == "ui_click_control" for fn in uia_click)

    uia_type = select_tools("type hello into the search textbox", tools)
    assert 1 <= len(uia_type) <= MAX_ROUTED_TOOLS
    assert any(fn() == "ui_type_control" for fn in uia_type)

    multi = select_tools("run pytest job and set a 5 minute timer", tools)
    multi_names = {fn() for fn in multi}
    assert len(multi) <= MAX_ROUTED_TOOLS
    assert "start_job" in multi_names
    assert "set_timer" in multi_names
