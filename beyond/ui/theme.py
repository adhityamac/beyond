"""Dark frosted-glass theme tokens and Windows DWM styling helpers."""

from __future__ import annotations

import ctypes
import sys
from typing import Any

HUD_BG = "rgba(18, 18, 22, 228)"
HUD_SURFACE = "rgba(28, 28, 34, 235)"
HUD_USER_BUBBLE = "rgba(59, 130, 246, 48)"
HUD_BOT_BUBBLE = "rgba(39, 39, 46, 220)"
HUD_BORDER = "rgba(255, 255, 255, 34)"
HUD_TEXT = "#f4f4f5"
HUD_MUTED = "#a1a1aa"
HUD_ACCENT = "#10b981"
HUD_DANGER = "#ef4444"
HUD_WARN = "#f59e0b"

STATE_STYLES: dict[str, tuple[str, str]] = {
    "idle": ("#64748b", "Idle"),
    "listening": ("#10b981", "Listening"),
    "thinking": ("#f59e0b", "Thinking"),
    "speaking": ("#06b6d4", "Speaking"),
    "dnd": ("#8b5cf6", "DND"),
}

PILL_WIDTH = 220
PILL_HEIGHT = 46
DRAWER_WIDTH = 384
DRAWER_HEIGHT = 480
SCREEN_MARGIN = 18


def apply_windows_backdrop(widget: Any) -> None:
    """Apply Windows 11 rounded corners and subtle backdrop when running on Win32."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        dwmapi = ctypes.windll.dwmapi
        # DWMWA_WINDOW_CORNER_PREFERENCE = 33, DWMWCP_ROUND = 2
        corner_pref = ctypes.c_int(2)
        dwmapi.DwmSetWindowAttribute(
            hwnd, 33, ctypes.byref(corner_pref), ctypes.sizeof(corner_pref)
        )
        # DWMWA_SYSTEMBACKDROP_TYPE = 38, DWMSBT_TRANSIENTWINDOW (Acrylic) = 3
        backdrop = ctypes.c_int(3)
        dwmapi.DwmSetWindowAttribute(
            hwnd, 38, ctypes.byref(backdrop), ctypes.sizeof(backdrop)
        )
    except Exception:
        pass


def hud_stylesheet() -> str:
    """Return the QSS stylesheet for the Beyond Floating HUD."""
    return f"""
    QWidget#BeyondHudRoot {{
        background-color: {HUD_BG};
        border: 1px solid {HUD_BORDER};
        border-radius: 18px;
        color: {HUD_TEXT};
        font-family: "Segoe UI", "Inter", sans-serif;
    }}
    QLabel {{
        color: {HUD_TEXT};
        background: transparent;
    }}
    QPushButton {{
        background-color: rgba(255, 255, 255, 16);
        color: {HUD_TEXT};
        border: 1px solid {HUD_BORDER};
        border-radius: 10px;
        padding: 4px 10px;
        font-size: 12px;
    }}
    QPushButton:hover {{
        background-color: rgba(255, 255, 255, 28);
    }}
    QPushButton#ApproveBtn {{
        background-color: rgba(16, 185, 129, 190);
        border-color: rgba(16, 185, 129, 230);
        font-weight: 600;
    }}
    QPushButton#DenyBtn {{
        background-color: rgba(239, 68, 68, 175);
        border-color: rgba(239, 68, 68, 220);
        font-weight: 600;
    }}
    QLineEdit {{
        background-color: {HUD_SURFACE};
        color: {HUD_TEXT};
        border: 1px solid {HUD_BORDER};
        border-radius: 12px;
        padding: 7px 12px;
        font-size: 13px;
    }}
    QLineEdit:focus {{
        border-color: {HUD_ACCENT};
    }}
    QScrollArea {{
        background: transparent;
        border: none;
    }}
    QScrollBar:vertical {{
        width: 6px;
        background: transparent;
    }}
    QScrollBar::handle:vertical {{
        background: rgba(255, 255, 255, 45);
        border-radius: 3px;
    }}
    QTabWidget::pane {{
        border: 1px solid {HUD_BORDER};
        border-radius: 10px;
        background: transparent;
    }}
    QTabBar::tab {{
        background: rgba(255, 255, 255, 10);
        color: {HUD_MUTED};
        border: 1px solid {HUD_BORDER};
        border-bottom: none;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 5px 10px;
        margin-right: 4px;
        font-size: 12px;
    }}
    QTabBar::tab:selected {{
        background: rgba(255, 255, 255, 24);
        color: {HUD_TEXT};
        font-weight: 600;
    }}
    QComboBox {{
        background-color: {HUD_SURFACE};
        color: {HUD_TEXT};
        border: 1px solid {HUD_BORDER};
        border-radius: 8px;
        padding: 4px 8px;
        font-size: 12px;
    }}
    QCheckBox {{
        color: {HUD_TEXT};
        font-size: 12px;
        spacing: 6px;
    }}
    """
