"""Beyond tool modules and registry builder."""

from beyond.tools.apps import make_app_tools
from beyond.tools.clipboard import clipboard_read, clipboard_write
from beyond.tools.files_extra import make_file_extra_tools
from beyond.tools.knowledge_tools import make_knowledge_tools
from beyond.tools.proactive_tools import make_proactive_tools
from beyond.tools.registry import build_tool_registry
from beyond.tools.routines import make_routine_tools
from beyond.tools.system import (
    brightness_control,
    media_control,
    system_power,
    system_status,
    volume_control,
)
from beyond.tools.timer_tools import make_timer_tools
from beyond.tools.vision import get_active_window, make_vision_tools
from beyond.tools.web_reader import fetch_webpage
from beyond.tools.windows import (
    close_window,
    focus_window,
    list_windows,
    snap_window,
)

__all__ = [
    "brightness_control",
    "build_tool_registry",
    "clipboard_read",
    "clipboard_write",
    "close_window",
    "fetch_webpage",
    "focus_window",
    "get_active_window",
    "list_windows",
    "make_app_tools",
    "make_file_extra_tools",
    "make_knowledge_tools",
    "make_proactive_tools",
    "make_routine_tools",
    "make_timer_tools",
    "make_vision_tools",
    "media_control",
    "snap_window",
    "system_power",
    "system_status",
    "volume_control",
]
