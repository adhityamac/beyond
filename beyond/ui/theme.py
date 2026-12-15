"""White frosted-glass theme tokens and Windows DWM styling helpers."""

from __future__ import annotations

import ctypes
import sys
from typing import Any

HUD_BG = "rgba(248, 250, 253, 238)"
HUD_SURFACE = "rgba(255, 255, 255, 228)"
HUD_USER_BUBBLE = "rgba(59, 130, 246, 26)"
HUD_BOT_BUBBLE = "rgba(241, 245, 249, 235)"
HUD_BORDER = "rgba(15, 23, 42, 22)"
HUD_TEXT = "#0f172a"
HUD_MUTED = "#475569"
HUD_ACCENT = "#2563eb"
HUD_DANGER = "#b91c1c"
HUD_WARN = "#d97706"
HUD_WARN_BG = "rgba(245, 158, 11, 36)"
HUD_WARN_BORDER = "rgba(217, 119, 6, 160)"
HUD_WARN_TEXT = "#92400e"
DEFAULT_ORB_ACCENT = "#3b82f6"

STATE_STYLES: dict[str, tuple[str, str]] = {
    "idle": ("#64748b", "Idle"),
    "listening": ("#10b981", "Listening"),
    "thinking": ("#f59e0b", "Thinking"),
    "speaking": ("#2563eb", "Speaking"),
    "dnd": ("#8b5cf6", "DND"),
}

ORB_SIZE = 84
ORB_HEADER_SIZE = 104
ORB_DOCK_WIDTH = 104
ORB_DOCK_HEIGHT = 112
PILL_WIDTH = ORB_DOCK_WIDTH
PILL_HEIGHT = ORB_DOCK_HEIGHT
DRAWER_WIDTH = 408
DRAWER_HEIGHT = 560
SCREEN_MARGIN = 18


def apply_windows_backdrop(widget: Any, enabled: bool = True) -> None:
    """Apply or clear Windows 11 rounded corners and Acrylic backdrop on Win32."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        dwmapi = ctypes.windll.dwmapi
        corner_pref = ctypes.c_int(2 if enabled else 1)
        dwmapi.DwmSetWindowAttribute(
            hwnd, 33, ctypes.byref(corner_pref), ctypes.sizeof(corner_pref)
        )
        backdrop = ctypes.c_int(3 if enabled else 1)
        dwmapi.DwmSetWindowAttribute(
            hwnd, 38, ctypes.byref(backdrop), ctypes.sizeof(backdrop)
        )
    except Exception:
        pass


def hud_stylesheet() -> str:
    """Return the QSS stylesheet for the Beyond White Glassmorphism HUD."""
    return f"""
    QWidget#BeyondHudRoot {{
        background-color: transparent;
        color: {HUD_TEXT};
        font-family: "Segoe UI Variable", "Segoe UI", sans-serif;
    }}
    QLabel {{
        color: {HUD_TEXT};
        background: transparent;
    }}
    QLabel#OrbDockBadge {{
        background-color: rgba(255, 255, 255, 230);
        border: 1px solid rgba(15, 23, 42, 24);
        border-radius: 10px;
        padding: 2px 9px;
        font-size: 11px;
        font-weight: 600;
        color: {HUD_TEXT};
    }}
    QLabel#HudStatePill {{
        background-color: rgba(15, 23, 42, 10);
        border: 1px solid rgba(15, 23, 42, 16);
        border-radius: 10px;
        padding: 2px 10px;
        font-size: 11.5px;
        font-weight: 600;
        color: {HUD_MUTED};
    }}
    QPushButton {{
        background-color: rgba(15, 23, 42, 10);
        color: {HUD_TEXT};
        border: 1px solid {HUD_BORDER};
        border-radius: 10px;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: rgba(15, 23, 42, 20);
    }}
    QPushButton:focus {{
        border: 2px solid {HUD_ACCENT};
    }}
    QPushButton#ApproveBtn {{
        background-color: #047857;
        color: #ffffff;
        border-color: #065f46;
        font-weight: 600;
    }}
    QPushButton#ApproveBtn:hover {{
        background-color: #065f46;
    }}
    QPushButton#DenyBtn {{
        background-color: #b91c1c;
        color: #ffffff;
        border-color: #991b1b;
        font-weight: 600;
    }}
    QPushButton#DenyBtn:hover {{
        background-color: #991b1b;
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
    QFrame#ChatComposerCard {{
        background-color: rgba(255, 255, 255, 248);
        border: 1px solid rgba(15, 23, 42, 22);
        border-radius: 18px;
    }}
    QLineEdit#ChatPillInput {{
        background: transparent;
        border: none;
        color: {HUD_TEXT};
        padding: 4px 2px;
        font-size: 13px;
    }}
    QPushButton#ChatMicBtn {{
        background-color: #f1f5f9;
        color: transparent;
        border: 1px solid rgba(15, 23, 42, 16);
        border-radius: 16px;
        font-size: 1px;
        padding: 0px;
    }}
    QPushButton#ChatMicBtn:hover {{
        background-color: #e2e8f0;
    }}
    QPushButton#ChatMicBtn:checked {{
        background-color: #ef4444;
        border-color: #dc2626;
    }}
    QPushButton#ChatSendBtn {{
        background-color: #0f172a;
        color: #ffffff;
        border: none;
        border-radius: 16px;
        font-size: 14px;
        font-weight: 700;
        padding: 0px;
    }}
    QPushButton#ChatSendBtn:hover {{
        background-color: #1e293b;
    }}
    QPushButton#ChatActionBtn {{
        background-color: rgba(15, 23, 42, 8);
        color: {HUD_MUTED};
        border: none;
        border-radius: 12px;
        font-size: 11.5px;
        font-weight: 600;
        padding: 4px 10px;
    }}
    QPushButton#ChatActionBtn:hover {{
        color: {HUD_TEXT};
        background-color: rgba(15, 23, 42, 18);
    }}
    QTabWidget::pane {{
        border: none;
        background: transparent;
    }}
    QTabWidget::tab-bar {{
        alignment: center;
    }}
    QTabBar {{
        background: transparent;
        border: none;
    }}
    QTabBar::tab {{
        background: transparent;
        color: {HUD_MUTED};
        padding: 5px 14px;
        margin: 0px 2px;
        border: none;
        border-radius: 10px;
        font-size: 12px;
        font-weight: 600;
    }}
    QTabBar::tab:selected {{
        color: {HUD_TEXT};
        background-color: rgba(15, 23, 42, 12);
    }}
    QTabBar::tab:hover {{
        color: {HUD_TEXT};
    }}
    QTabBar::tab:focus {{
        border: 2px solid {HUD_ACCENT};
    }}
    QScrollArea, QScrollArea > QWidget > QWidget {{
        background: transparent;
        border: none;
    }}
    QScrollBar:vertical {{
        width: 5px;
        background: transparent;
        margin: 2px 0;
    }}
    QScrollBar::handle:vertical {{
        background: rgba(15, 23, 42, 35);
        border-radius: 2px;
        min-height: 24px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    QCheckBox {{
        color: {HUD_TEXT};
        spacing: 8px;
        font-size: 12px;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 5px;
        border: 1px solid rgba(15, 23, 42, 45);
        background: {HUD_SURFACE};
    }}
    QCheckBox::indicator:checked {{
        background: {HUD_ACCENT};
        border-color: {HUD_ACCENT};
    }}
    QCheckBox:focus {{
        color: {HUD_ACCENT};
    }}
    QCheckBox:focus::indicator {{
        border: 2px solid {HUD_ACCENT};
    }}
    QComboBox, QDoubleSpinBox {{
        background-color: {HUD_SURFACE};
        color: {HUD_TEXT};
        border: 1px solid {HUD_BORDER};
        border-radius: 8px;
        padding: 4px 10px;
        font-size: 12px;
    }}
    QComboBox:focus, QDoubleSpinBox:focus {{
        border: 2px solid {HUD_ACCENT};
    }}
    QComboBox QAbstractItemView {{
        background-color: #ffffff;
        color: {HUD_TEXT};
        selection-background-color: rgba(37, 99, 235, 35);
        border: 1px solid {HUD_BORDER};
    }}
    QFrame#ToolChip {{
        background-color: rgba(15, 23, 42, 8);
        border: 1px solid rgba(15, 23, 42, 18);
        border-radius: 10px;
    }}
    QLabel#MuteBadge {{
        background-color: #ef4444;
        color: #ffffff;
        border-radius: 6px;
        padding: 1px 6px;
        font-size: 10px;
        font-weight: 700;
    }}
    QSizeGrip {{
        background: transparent;
    }}
    """
