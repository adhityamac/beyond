"""Qt widget and thread-safe signal bridge for the Beyond Floating HUD."""

from __future__ import annotations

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
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from beyond.ui.drawer import TranscriptDrawer
from beyond.ui.theme import (
    DRAWER_HEIGHT,
    DRAWER_WIDTH,
    PILL_HEIGHT,
    PILL_WIDTH,
    SCREEN_MARGIN,
    STATE_STYLES,
    apply_windows_backdrop,
    hud_stylesheet,
)
from beyond.ui.waveform import WaveformWidget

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


class _HudWidget(QWidget):
    """Frameless always-on-top frosted-glass pill + expandable drawer."""

    def __init__(self, controller: BeyondHud) -> None:
        super().__init__(None)
        self._controller = controller
        self._expanded = False
        self._drag_origin: QPoint | None = None
        self._win_origin: QPoint | None = None
        self._dragged = False

        self.setObjectName("BeyondHudRoot")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(hud_stylesheet())

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._header = QWidget(self)
        self._header.setFixedHeight(PILL_HEIGHT)
        header_row = QHBoxLayout(self._header)
        header_row.setContentsMargins(12, 6, 10, 6)
        header_row.setSpacing(8)

        self.waveform = WaveformWidget(self._header)
        self.waveform.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        header_row.addWidget(self.waveform)

        self._state_label = QLabel("Beyond · Idle", self._header)
        self._state_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._state_label.setStyleSheet("font-weight: 600; font-size: 13px;")
        header_row.addWidget(self._state_label, stretch=1)

        self._expand_btn = QPushButton("▲", self._header)
        self._expand_btn.setFixedSize(26, 26)
        self._expand_btn.clicked.connect(self.toggle_expanded)
        header_row.addWidget(self._expand_btn)

        root.addWidget(self._header)

        self.drawer = TranscriptDrawer(self)
        self.drawer.hide()
        root.addWidget(self.drawer, stretch=1)

        self._anim = QPropertyAnimation(self, b"geometry", self)
        self._anim.setDuration(190)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._place_initial()
        apply_windows_backdrop(self)

    def _place_initial(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            x = geo.right() - PILL_WIDTH - SCREEN_MARGIN
            y = geo.bottom() - PILL_HEIGHT - SCREEN_MARGIN
        else:
            x, y = 40, 40
        self.setGeometry(x, y, PILL_WIDTH, PILL_HEIGHT)

    def set_expanded(self, expanded: bool) -> None:
        """Smoothly animate between compact pill and expanded drawer."""
        if self._expanded == expanded:
            return
        self._expanded = expanded
        self._expand_btn.setText("▼" if expanded else "▲")
        self.drawer.setVisible(expanded)

        cur = self.geometry()
        target_w = DRAWER_WIDTH if expanded else PILL_WIDTH
        target_h = DRAWER_HEIGHT if expanded else PILL_HEIGHT
        # Keep bottom-right corner anchored while expanding upward/leftward
        new_x = max(8, cur.right() - target_w + 1)
        new_y = max(8, cur.bottom() - target_h + 1)
        self._anim.stop()
        self._anim.setStartValue(cur)
        self._anim.setEndValue(QRect(new_x, new_y, target_w, target_h))
        self._anim.start()

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def apply_state(self, state: str, title: str) -> None:
        normalized = str(state or "idle").strip().lower()
        _, label = STATE_STYLES.get(normalized, STATE_STYLES["idle"])
        self._state_label.setText(f"{title} · {label}")
        self.waveform.set_state(normalized)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() <= PILL_HEIGHT:
            self._drag_origin = event.globalPosition().toPoint()
            self._win_origin = self.pos()
            self._dragged = False
            self.grabMouse()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_origin is not None and self._win_origin is not None:
            delta = event.globalPosition().toPoint() - self._drag_origin
            if abs(delta.x()) > 4 or abs(delta.y()) > 4:
                self._dragged = True
            self.move(self._win_origin + delta)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_origin is not None:
            self.releaseMouse()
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
