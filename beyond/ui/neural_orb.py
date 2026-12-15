"""PySide6 Neural Orb widget powered by orb-ui (WebEngine) with 2D fallback."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QStackedLayout, QWidget

from beyond.ui.orb_states import DEFAULT_ORB_ACCENT, PARAM_INDEX, OrbStateTracker

_ORB_HTML = Path(__file__).resolve().parent / "orb_web" / "dist" / "index.html"


def _can_use_webengine() -> bool:
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return False
    if not _ORB_HTML.is_file():
        return False
    try:
        from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: F401

        return True
    except Exception:
        return False


class _Orb2DFallback(QWidget):
    """Lightweight 2D QPainter orb fallback for offscreen tests or headless mode."""

    def __init__(self, tracker: OrbStateTracker, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tracker = tracker
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def paintEvent(self, event: object) -> None:
        t, _dt, state, p, _age = self._tracker.step()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5
        r = min(w, h) * 0.34 * (1.0 + 0.04 * math.sin(t * 2.5) + 0.12 * self._tracker.amp)
        base = QColor(self._tracker.accent)
        if not base.isValid():
            base = QColor(DEFAULT_ORB_ACCENT)
        if self._tracker.dimmed:
            base.setAlpha(120)

        grad = QRadialGradient(cx, cy, r * 1.45)
        grad.setColorAt(0.0, QColor(255, 195, 110, 235 if not self._tracker.dimmed else 120))
        grad.setColorAt(0.42, QColor(base.red(), base.green(), base.blue(), 190 if not self._tracker.dimmed else 95))
        grad.setColorAt(1.0, QColor(base.red(), base.green(), base.blue(), 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawEllipse(int(cx - r * 1.45), int(cy - r * 1.45), int(r * 2.9), int(r * 2.9))
        if p[PARAM_INDEX["ring"]] > 0.05 or state == "tool":
            painter.setPen(QPen(QColor(255, 165, 80, 210), 1.6))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(int(cx - r * 1.15), int(cy - r * 0.42), int(r * 2.3), int(r * 0.84))


class NeuralOrbWidget(QWidget):
    """Public Neural Orb widget hosting orb-ui via QWebEngineView with 2D fallback."""

    def __init__(self, parent: QWidget | None = None, size: int = 84) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._tracker = OrbStateTracker()
        self._web_ready = False
        self._web_view = None
        self._error_until = 0.0
        self._last_web_push = 0.0
        self._last_payload = ""

        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._fallback = _Orb2DFallback(self._tracker, self)
        self._stack.addWidget(self._fallback)

        if _can_use_webengine():
            try:
                from PySide6.QtWebEngineWidgets import QWebEngineView

                view = QWebEngineView(self)
                view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
                view.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
                view.setStyleSheet("background: transparent;")
                view.page().setBackgroundColor(Qt.GlobalColor.transparent)
                view.loadFinished.connect(self._on_web_loaded)
                view.load(QUrl.fromLocalFile(str(_ORB_HTML)))
                self._stack.addWidget(view)
                self._stack.setCurrentWidget(view)
                self._web_view = view
            except Exception:
                self._web_view = None

        self._timer = QTimer(self)
        self._timer.setInterval(33 if self._web_view is not None else 16)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def _on_web_loaded(self, ok: bool) -> None:
        if not ok:
            self._stack.setCurrentWidget(self._fallback)
            return
        self._web_ready = True
        if self._timer.isActive():
            self._timer.stop()
        self._push_web()

    def _orb_ui_state(self) -> str:
        if time.monotonic() < self._error_until:
            return "error"
        phase = self._tracker.phase
        if phase in ("listening", "thinking", "speaking"):
            return phase
        return "idle"

    def _push_web(self) -> None:
        if not self._web_ready or self._web_view is None:
            return
        state = self._orb_ui_state()
        lvl = self._tracker.target_level
        payload = json.dumps(
            {
                "state": state,
                "inputVolume": round(lvl, 3) if state == "listening" else 0.0,
                "outputVolume": round(lvl, 3) if state == "speaking" else 0.0,
                "size": max(32, min(self.width(), self.height())),
                "accent": self._tracker.accent,
            }
        )
        if payload == self._last_payload:
            return
        self._last_payload = payload
        self._web_view.page().runJavaScript(f"window.beyondOrb && window.beyondOrb.update({payload});")

    def _tick(self) -> None:
        if self._web_view is not None and self._web_ready:
            return
        self._fallback.update()

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._push_web()

    def set_state(self, state: str) -> None:
        """Map Beyond voice state (idle/listening/thinking/speaking/dnd) to orb-ui state."""
        norm = str(state or "idle").strip().lower()
        self._tracker.dimmed = norm == "dnd"
        self._tracker.phase = "idle" if norm == "dnd" else norm
        self._push_web()

    def set_level(self, level: float) -> None:
        """Set normalized audio level in [0.0, 1.0]."""
        self._tracker.target_level = max(0.0, min(1.0, float(level)))
        now = time.monotonic()
        if now - self._last_web_push >= 0.033:
            self._last_web_push = now
            self._push_web()

    def trigger_wake(self) -> None:
        self._tracker.wake_at = time.monotonic()
        self._push_web()

    def trigger_done(self) -> None:
        self._tracker.done_at = time.monotonic()
        self._push_web()

    def trigger_error(self) -> None:
        now = time.monotonic()
        self._tracker.error_at = now
        self._error_until = now + 2.6
        self._push_web()

    def set_tool_active(self, active: bool) -> None:
        self._tracker.tools = 1 if active else 0
        self._push_web()

    def set_effort(self, level: str) -> None:
        norm = str(level or "normal").strip().lower()
        if norm in ("easy", "normal", "hard"):
            self._tracker.effort = norm
            self._push_web()

    def set_accent(self, hex_color: str) -> None:
        if hex_color and QColor(hex_color).isValid():
            self._tracker.accent = hex_color
            self._push_web()

    def stop(self) -> None:
        """Stop the render timer and dispose WebEngine view if present."""
        if self._timer.isActive():
            self._timer.stop()
        if self._web_view is not None:
            try:
                self._web_view.setPage(None)
                self._web_view.deleteLater()
            except Exception:
                pass
            self._web_view = None

    def closeEvent(self, event: object) -> None:
        self.stop()
        super().closeEvent(event)  # type: ignore[arg-type]
