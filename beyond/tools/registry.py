"""Tool registry assembly for Beyond."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from beyond.jobs import JobManager
from beyond.timers import TimerManager
from beyond.tools.apps import make_app_tools
from beyond.tools.browser_axtree import make_browser_axtree_tool
from beyond.tools.browser_control import make_browser_control_tools
from beyond.tools.clipboard import clipboard_read, clipboard_write
from beyond.tools.connectors import make_connector_tools
from beyond.tools.files_extra import make_file_extra_tools
from beyond.tools.job_tools import make_job_tools
from beyond.tools.routines import make_routine_tools
from beyond.tools.system import (
    brightness_control,
    media_control,
    play_spotify,
    system_power,
    system_status,
    volume_control,
)
from beyond.tools.timer_tools import make_timer_tools
from beyond.tools.uia import UIABackend, make_uia_tools
from beyond.tools.vision import get_active_window, make_vision_tools
from beyond.tools.web_reader import make_web_reader_tool
from beyond.tools.windows import (
    close_window,
    focus_window,
    list_windows,
    snap_window,
)


def build_tool_registry(
    apps: Mapping[str, str],
    allowed_dirs: Sequence[Path],
    timer_manager: TimerManager,
    memory_tools: Sequence[Callable] = (),
    routines: Mapping[str, Mapping[str, Any]] | None = None,
    say_fn: Callable[[str], Any] | None = None,
    vision_model: str | None = None,
    proactive_tools: Sequence[Callable] = (),
    knowledge_tools: Sequence[Callable] = (),
    research_tools: Sequence[Callable] = (),
    extra_tools: Mapping[str, Callable] | None = None,
    job_manager: JobManager | None = None,
    uia_backend: UIABackend | None = None,
    browser_enabled: bool = False,
    connectors_enabled: bool = False,
) -> dict[str, Callable]:
    """Assemble the complete tool dictionary keyed by function name.

    Args:
        apps: Whitelisted application command mapping.
        allowed_dirs: Sandboxed directories for file discovery and opening.
        timer_manager: Shared background timer manager.
        memory_tools: Optional sequence of memory tool callables (e.g. remember, recall, forget).
        routines: Optional mapping of declarative routines. When provided (even if empty),
            window management and routine tools are also registered.
        say_fn: Optional speech callback for routine ``say`` steps.
        vision_model: Optional Ollama model name for on-demand screen inspection.
            ``get_active_window`` is always registered; ``inspect_screen`` is added
            when ``vision_model`` is provided.
        proactive_tools: Optional sequence of proactive tool callables (e.g. set_dnd,
            watch_process, briefing_now).
        knowledge_tools: Optional sequence of knowledge tool callables (e.g.
            search_notes, index_knowledge, recall_conversations).
        extra_tools: Optional mapping of additional ``{tool_name: callable}`` tools
            (e.g. dynamically discovered MCP server tools).
        job_manager: Optional ``JobManager`` to register background job tools
            (``start_job``, ``list_jobs``, ``cancel_job``).
        uia_backend: Optional ``UIABackend`` implementation for Windows UI Automation
            tools (``ui_inspect_window``, ``ui_click_control``, ``ui_type_control``).

    Returns:
        Mapping of ``{tool_name: callable}`` suitable for Ollama tool calling.
    """
    app_tools = make_app_tools(apps=apps, allowed_dirs=allowed_dirs)
    file_extra_tools = make_file_extra_tools(allowed_dirs)
    timer_tools = make_timer_tools(timer_manager)
    uia_tools = make_uia_tools(backend=uia_backend)

    all_tools: list[Callable] = [
        *app_tools,
        *file_extra_tools,
        clipboard_read,
        clipboard_write,
        system_status,
        volume_control,
        media_control,
        play_spotify,
        brightness_control,
        system_power,
        make_web_reader_tool(),
        *timer_tools,
        *uia_tools,
        *memory_tools,
        *proactive_tools,
        *knowledge_tools,
        *research_tools,
    ]
    if job_manager is not None:
        all_tools.extend(make_job_tools(job_manager, allowed_dirs=allowed_dirs))
    if browser_enabled:
        all_tools.append(make_browser_axtree_tool())
        all_tools.extend(make_browser_control_tools())
    if connectors_enabled:
        all_tools.extend(make_connector_tools(allowed_dirs))
    if vision_model:
        all_tools.extend(make_vision_tools(model=vision_model))
    else:
        all_tools.append(get_active_window)

    if routines is not None:
        all_tools.extend([list_windows, focus_window, snap_window, close_window])
        actions = {fn.__name__: fn for fn in all_tools}
        routine_tools = make_routine_tools(
            routines=routines,
            actions=actions,
            say_fn=say_fn,
        )
        all_tools.extend(routine_tools)

    registry = {fn.__name__: fn for fn in all_tools}
    if extra_tools:
        for name, fn in extra_tools.items():
            registry[str(name)] = fn
    return registry
