"""60 FPS animated audio waveform & state indicator widget."""

from __future__ import annotations

import math
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QWidget

from beyond.ui.theme import STATE_STYLES


class WaveformWidget(QWidget):
    """Compact multi-bar waveform driven by mic/TTS levels and voice state."""

    BAR_COUNT = 7

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(48, 24)
        self._state = "idle"
        self._muted = False
        self._followup = False
        self._target_level = 0.0
        self._smooth_level = 0.0
        self._phase = 0.0

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 FPS
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def set_state(self, state: str) -> None:
        """Update the current voice state for color and animation style."""
        normalized = str(state or "idle").strip().lower()
        self._state = normalized if normalized in STATE_STYLES else "idle"
        if self._state in {"idle", "dnd"}:
            self._target_level = 0.0
        if self._state != "dnd" and not self._muted and not self._timer.isActive():
            self._timer.start()
        self.update()

    def set_level(self, level: float) -> None:
        """Set normalized audio level in [0.0, 1.0]."""
        self._target_level = max(0.0, min(1.0, float(level)))
        if self._target_level > 0.005 and not self._timer.isActive():
            self._timer.start()

    def set_muted(self, muted: bool) -> None:
        """Dim waveform bars when Mic Mute is active."""
        self._muted = bool(muted)
        if self._muted:
            self._target_level = 0.0
        elif not self._timer.isActive():
            self._timer.start()
        self.update()

    def set_followup(self, active: bool) -> None:
        """Indicate whether the post-reply follow-up listening window is active."""
        self._followup = bool(active)
        self.update()

    def _tick(self) -> None:
        self._phase += 0.22
        if self._state == "speaking":
            # Subtle synthetic cadence when TTS is speaking
            target = 0.35 + 0.35 * abs(math.sin(self._phase * 0.9))
        elif self._state == "thinking":
            target = 0.22 + 0.14 * abs(math.sin(self._phase * 0.5))
        elif self._state == "listening":
            target = max(0.16, self._target_level)
        elif self._muted or self._state == "dnd":
            target = 0.0
        else:
            target = 0.07 + 0.04 * abs(math.sin(self._phase * 0.25))

        self._smooth_level += (target - self._smooth_level) * 0.28
        if (self._muted or self._state == "dnd") and self._smooth_level < 0.005:
            self._smooth_level = 0.0
            if self._timer.isActive():
                self._timer.stop()
        self.update()

    def stop(self) -> None:
        """Stop the waveform animation timer."""
        if self._timer.isActive():
            self._timer.stop()

    def closeEvent(self, event: object) -> None:
        self.stop()
        super().closeEvent(event)  # type: ignore[arg-type]

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        color_hex, _ = STATE_STYLES.get(self._state, STATE_STYLES["idle"])
        color = QColor("#52525b" if self._muted else color_hex)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)

        w = self.width()
        h = self.height()
        bar_w = 3
        gap = 3
        total_w = self.BAR_COUNT * bar_w + (self.BAR_COUNT - 1) * gap
        start_x = (w - total_w) // 2

        for idx in range(self.BAR_COUNT):
            dist_center = abs(idx - (self.BAR_COUNT - 1) / 2.0) / 3.0
            envelope = 1.0 - 0.45 * dist_center
            wave = 0.65 + 0.35 * math.sin(self._phase + idx * 0.85)
            amp = self._smooth_level * envelope * wave
            bar_h = max(4, int(4 + amp * (h - 6)))
            x = start_x + idx * (bar_w + gap)
            y = (h - bar_h) // 2
            painter.drawRoundedRect(x, y, bar_w, bar_h, 1.5, 1.5)
