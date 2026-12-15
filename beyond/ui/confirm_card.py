"""Interactive Tier-2 confirmation card with Approve/Deny and live countdown."""

from __future__ import annotations

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from beyond.ui.theme import HUD_TEXT, HUD_WARN_BG, HUD_WARN_BORDER, HUD_WARN_TEXT


class ConfirmationCard(QFrame):
    """Inline confirmation prompt for Tier-2 (CONFIRM_REQUIRED) tool calls."""

    decided = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ConfirmCard")
        self.setAccessibleName("Tool confirmation prompt")
        self.setStyleSheet(
            f"QFrame#ConfirmCard {{"
            f"  background-color: {HUD_WARN_BG};"
            f"  border: 1px solid {HUD_WARN_BORDER};"
            "  border-radius: 12px;"
            "}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        self._title = QLabel("Confirmation Required")
        self._title.setStyleSheet(f"font-weight: 600; font-size: 12px; color: {HUD_WARN_TEXT};")
        layout.addWidget(self._title)

        self._details = QLabel("")
        self._details.setWordWrap(True)
        self._details.setStyleSheet(f"font-size: 12px; color: {HUD_TEXT};")
        layout.addWidget(self._details)

        self._progress = QProgressBar()
        self._progress.setAccessibleName("Confirmation timeout remaining")
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(4)
        self._progress.setStyleSheet(
            "QProgressBar { background: rgba(15, 23, 42, 24); border-radius: 2px; }"
            "QProgressBar::chunk { background: #d97706; border-radius: 2px; }"
        )
        layout.addWidget(self._progress)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._approve_btn = QPushButton("Approve")
        self._approve_btn.setObjectName("ApproveBtn")
        self._approve_btn.setAccessibleName("Approve tool execution")
        self._approve_btn.setMinimumHeight(28)
        self._deny_btn = QPushButton("Deny")
        self._deny_btn.setObjectName("DenyBtn")
        self._deny_btn.setAccessibleName("Deny tool execution")
        self._deny_btn.setMinimumHeight(28)
        btn_row.addWidget(self._approve_btn)
        btn_row.addWidget(self._deny_btn)
        layout.addLayout(btn_row)

        self._approve_btn.clicked.connect(lambda: self._resolve(True))
        self._deny_btn.clicked.connect(lambda: self._resolve(False))

        self._remaining_ms = 0
        self._total_ms = 20000
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)
        self.hide()

    def show_prompt(self, tool_name: str, args_summary: str, timeout_s: float = 20.0) -> None:
        """Display the confirmation card and start its countdown."""
        self._title.setText(f"Confirm: {tool_name}")
        self._details.setText(args_summary or "(no arguments)")
        self._total_ms = max(1000, int(float(timeout_s) * 1000))
        self._remaining_ms = self._total_ms
        self._progress.setMaximum(self._total_ms)
        self._progress.setValue(self._remaining_ms)
        self.show()
        self._timer.start()

    def clear_prompt(self) -> None:
        """Stop countdown and hide the confirmation card."""
        self._timer.stop()
        self.hide()

    def _resolve(self, approved: bool) -> None:
        self.clear_prompt()
        self.decided.emit(approved)

    def _tick(self) -> None:
        self._remaining_ms = max(0, self._remaining_ms - 100)
        self._progress.setValue(self._remaining_ms)
        if self._remaining_ms <= 0:
            self.clear_prompt()
