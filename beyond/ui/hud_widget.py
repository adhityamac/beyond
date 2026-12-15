"""Qt widget and thread-safe signal bridge for the Beyond Floating Orb HUD."""

from __future__ import annotations

import ctypes
import sys
from typing import TYPE_CHECKING

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPoint,
    QPropertyAnimation,
    QRect,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QKeyEvent, QLinearGradient, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from beyond.ui.drawer import TranscriptDrawer
from beyond.ui.neural_orb import NeuralOrbWidget
from beyond.ui.theme import (
    DRAWER_HEIGHT,
    DRAWER_WIDTH,
    ORB_DOCK_HEIGHT,
    ORB_DOCK_WIDTH,
    ORB_HEADER_SIZE,
    ORB_SIZE,
    SCREEN_MARGIN,
    STATE_STYLES,
    apply_windows_backdrop,
    hud_stylesheet,
)

if TYPE_CHECKING:
    from beyond.ui.hud import BeyondHud

INTERRUPTIBLE_STATES = frozenset({"speaking", "thinking"})


class _HudBridge(QObject):
    """Thread-safe signal bridge from worker threads to the Qt UI thread."""

    state_signal = Signal(str)
    visible_signal = Signal(bool)
    level_signal = Signal(float)
    token_signal = Signal(str, str, bool)
    confirm_show_signal = Signal(str, str, float)
    confirm_hide_signal = Signal()
    expand_signal = Signal(bool)
    mute_signal = Signal(bool)
    close_signal = Signal()
    wake_signal = Signal()
    done_signal = Signal()
    error_signal = Signal()
    tool_active_signal = Signal(bool)
    effort_signal = Signal(str)
    accent_signal = Signal(str)
    configure_signal = Signal()


def _prefers_reduced_motion() -> bool:
    """Return True if the OS requests reduced UI animations."""
    if sys.platform != "win32":
        return False
    try:
        enabled = ctypes.c_int(1)
        # SPI_GETCLIENTAREAANIMATION = 0x1042
        if ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0):
            return enabled.value == 0
    except Exception:
        pass
    return False


class _HudWidget(QWidget):
    """Frameless always-on-top Floating Neural Orb Dock + White Glass Drawer."""

    def __init__(self, controller: BeyondHud) -> None:
        super().__init__(None)
        self._controller = controller
        self._expanded = False
        self._last_state = "idle"
        self._last_title = "Beyond"
        self._drag_origin: QPoint | None = None
        self._win_origin: QPoint | None = None
        self._dragged = False

        self.setObjectName("BeyondHudRoot")
        self.setAccessibleName("Beyond assistant HUD")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(hud_stylesheet())

        root = QVBoxLayout(self)
        root.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.setMinimumSize(0, 0)

        self._header = QWidget(self)
        self._header_layout = QVBoxLayout(self._header)
        self._header_layout.setContentsMargins(0, 0, 0, 0)

        self.orb = NeuralOrbWidget(self._header, size=ORB_SIZE)
        self.waveform = self.orb  # Backwards-compatible alias

        self._state_label = QLabel("Idle", self._header)
        self._state_label.setObjectName("OrbDockBadge")
        self._state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._state_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self._expand_btn = QPushButton("⌄", self._header)
        self._expand_btn.setFixedSize(28, 28)
        self._expand_btn.setAccessibleName("Collapse drawer")
        self._expand_btn.setToolTip("Collapse")
        self._expand_btn.clicked.connect(self.toggle_expanded)
        self._expand_btn.hide()

        self._top_bar = QHBoxLayout()
        self._top_bar.setContentsMargins(14, 10, 14, 0)
        self._top_bar.setSpacing(8)
        self._layout_collapsed_header()

        root.addWidget(self._header)

        self.drawer = TranscriptDrawer(self)
        self.drawer.setMinimumSize(0, 0)
        self.drawer.hide()
        root.addWidget(self.drawer, stretch=1)

        self._anim = QPropertyAnimation(self, b"geometry", self)
        self._anim.setDuration(0 if _prefers_reduced_motion() else 190)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._place_initial()
        apply_windows_backdrop(self, enabled=False)

    def _clear_header_layouts(self) -> None:
        while self._top_bar.count():
            item = self._top_bar.takeAt(0)
            if item.widget() is not None:
                item.widget().setParent(self._header)
        while self._header_layout.count():
            item = self._header_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().setParent(self._header)

    def _layout_collapsed_header(self) -> None:
        self._clear_header_layouts()
        self.orb.setFixedSize(ORB_SIZE, ORB_SIZE)
        self._expand_btn.hide()
        self._state_label.setObjectName("OrbDockBadge")
        self._state_label.setStyleSheet("")
        self._state_label.style().unpolish(self._state_label)
        self._state_label.style().polish(self._state_label)
        self._header.setFixedHeight(ORB_DOCK_HEIGHT)
        self._header_layout.setContentsMargins(8, 2, 8, 4)
        self._header_layout.setSpacing(2)
        self._header_layout.addWidget(self.orb, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._header_layout.addWidget(self._state_label, alignment=Qt.AlignmentFlag.AlignHCenter)

    def _layout_expanded_header(self) -> None:
        self._clear_header_layouts()
        self.orb.setFixedSize(ORB_HEADER_SIZE, ORB_HEADER_SIZE)
        self._expand_btn.show()
        self._state_label.setObjectName("HudStatePill")
        self._state_label.setStyleSheet("")
        self._state_label.style().unpolish(self._state_label)
        self._state_label.style().polish(self._state_label)
        self._header.setFixedHeight(148)
        self._header_layout.setContentsMargins(0, 0, 0, 4)
        self._header_layout.setSpacing(4)
        self._top_bar.addWidget(self._state_label)
        self._top_bar.addStretch(1)
        self._top_bar.addWidget(self._expand_btn)
        self._header_layout.addLayout(self._top_bar)
        self._header_layout.addWidget(self.orb, alignment=Qt.AlignmentFlag.AlignHCenter)

    def paintEvent(self, event: object) -> None:
        if not self._expanded:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        grad = QLinearGradient(0, 0, 0, rect.height())
        grad.setColorAt(0.0, QColor(255, 255, 255, 244))
        grad.setColorAt(1.0, QColor(242, 246, 252, 236))
        painter.setBrush(grad)
        painter.setPen(QPen(QColor(15, 23, 42, 24), 1))
        painter.drawRoundedRect(rect, 24, 24)
        # Subtle inner glass highlight
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 190), 1))
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 23, 23)

    def _place_initial(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            x = geo.right() - ORB_DOCK_WIDTH - SCREEN_MARGIN
            y = geo.bottom() - ORB_DOCK_HEIGHT - SCREEN_MARGIN
        else:
            x, y = 40, 40
        self.setGeometry(x, y, ORB_DOCK_WIDTH, ORB_DOCK_HEIGHT)

    def set_expanded(self, expanded: bool) -> None:
        """Smoothly animate between Floating Orb Dock and expanded Glass Drawer."""
        if self._expanded == expanded:
            return
        cur = self.geometry()
        screen = QApplication.screenAt(cur.center()) or QApplication.primaryScreen()
        if expanded and screen is not None:
            geo = screen.availableGeometry()
            target_w = min(DRAWER_WIDTH, max(280, geo.width() - 16))
            target_h = min(DRAWER_HEIGHT, max(320, geo.height() - 16))
        else:
            target_w = DRAWER_WIDTH if expanded else ORB_DOCK_WIDTH
            target_h = DRAWER_HEIGHT if expanded else ORB_DOCK_HEIGHT
        new_x = cur.right() - target_w + 1
        new_y = cur.bottom() - target_h + 1
        if screen is not None:
            geo = screen.availableGeometry()
            new_x = max(geo.left() + 8, min(new_x, geo.right() - target_w - 8))
            new_y = max(geo.top() + 8, min(new_y, geo.bottom() - target_h - 8))
        else:
            new_x = max(8, new_x)
            new_y = max(8, new_y)

        self._expanded = expanded
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus if expanded else Qt.FocusPolicy.StrongFocus)
        if expanded:
            self._layout_expanded_header()
        else:
            self._layout_collapsed_header()
        self.apply_state(self._last_state, self._last_title)
        self.drawer.setVisible(expanded)
        apply_windows_backdrop(self, enabled=expanded)

        self._anim.stop()
        self._anim.setDuration(0 if _prefers_reduced_motion() else 190)
        self._anim.setStartValue(cur)
        self._anim.setEndValue(QRect(new_x, new_y, target_w, target_h))
        self._anim.start()

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def apply_state(self, state: str, title: str) -> None:
        normalized = str(state or "idle").strip().lower()
        self._last_state = normalized
        self._last_title = title
        _, label = STATE_STYLES.get(normalized, STATE_STYLES["idle"])
        self.setAccessibleDescription(f"Status: {label}")
        if self._expanded:
            self._state_label.setText(f"{title} · {label}")
        else:
            self._state_label.setText(label)
        self.orb.set_state(normalized)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            if self.drawer.confirm_card.isVisible():
                self.drawer.confirm_card._resolve(False)
                event.accept()
                return
            if self._expanded:
                self.set_expanded(False)
                event.accept()
                return
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            if not self._expanded:
                self.toggle_expanded()
                event.accept()
                return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        header_h = self._header.height()
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() <= header_h:
            self._drag_origin = event.globalPosition().toPoint()
            self._win_origin = self.pos()
            self._dragged = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_origin is not None and self._win_origin is not None:
            delta = event.globalPosition().toPoint() - self._drag_origin
            if abs(delta.x()) > 4 or abs(delta.y()) > 4:
                self._dragged = True
            target = self._win_origin + delta
            screen = QApplication.screenAt(target) or QApplication.primaryScreen()
            if screen is not None:
                geo = screen.availableGeometry()
                keep = min(48, self.width())
                target.setX(max(geo.left() - self.width() + keep, min(target.x(), geo.right() - keep)))
                target.setY(max(geo.top(), min(target.y(), geo.bottom() - keep)))
            self.move(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_origin is not None:
            was_dragged = self._dragged
            self._drag_origin = None
            self._win_origin = None
            self._dragged = False
            if not was_dragged:
                if self._controller.current_state() in INTERRUPTIBLE_STATES:
                    self._controller._trigger_interrupt()
                else:
                    self.toggle_expanded()
            event.accept()
            return
        super().mouseReleaseEvent(event)
