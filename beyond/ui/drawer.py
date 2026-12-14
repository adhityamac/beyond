"""Expandable chat/transcript drawer with quick text input bar."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from beyond.ui.confirm_card import ConfirmationCard
from beyond.ui.theme import HUD_BOT_BUBBLE, HUD_USER_BUBBLE


class TranscriptDrawer(QWidget):
    """Scrollable conversation drawer + inline confirmation card + text input."""

    text_submitted = Signal(str)
    confirmation_decided = Signal(bool)
    stop_clicked = Signal()
    mute_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._muted = False
        self._active_bot_label: QLabel | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 4, 10, 10)
        root.setSpacing(8)

        self.confirm_card = ConfirmationCard(self)
        self.confirm_card.decided.connect(self.confirmation_decided.emit)
        root.addWidget(self.confirm_card)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._feed_container = QWidget()
        self._feed_layout = QVBoxLayout(self._feed_container)
        self._feed_layout.setContentsMargins(2, 4, 2, 4)
        self._feed_layout.setSpacing(6)
        self._feed_layout.addStretch(1)

        self._scroll.setWidget(self._feed_container)
        root.addWidget(self._scroll, stretch=1)

        input_row = QHBoxLayout()
        input_row.setSpacing(6)

        self._input = QLineEdit(self)
        self._input.setPlaceholderText("Ask Beyond anything...")
        self._input.returnPressed.connect(self._submit_input)
        input_row.addWidget(self._input, stretch=1)

        self._send_btn = QPushButton("Send", self)
        self._send_btn.clicked.connect(self._submit_input)
        input_row.addWidget(self._send_btn)

        self._mute_btn = QPushButton("Mute", self)
        self._mute_btn.setCheckable(True)
        self._mute_btn.clicked.connect(self._on_mute_clicked)
        input_row.addWidget(self._mute_btn)

        self._stop_btn = QPushButton("Stop", self)
        self._stop_btn.clicked.connect(self.stop_clicked.emit)
        input_row.addWidget(self._stop_btn)

        root.addLayout(input_row)

    def append_token(self, text: str, role: str = "assistant", done: bool = False) -> None:
        """Append a user utterance or streaming assistant token to the feed."""
        if role == "user":
            self._active_bot_label = None
            if text.strip():
                self._add_bubble(text.strip(), is_user=True)
            return

        if text:
            if self._active_bot_label is None:
                self._active_bot_label = self._add_bubble(text, is_user=False)
            else:
                self._active_bot_label.setText(self._active_bot_label.text() + text)
            self._scroll_to_bottom()
        if done:
            self._active_bot_label = None

    def _add_bubble(self, text: str, is_user: bool) -> QLabel:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bg = HUD_USER_BUBBLE if is_user else HUD_BOT_BUBBLE
        label.setStyleSheet(
            f"background-color: {bg}; border-radius: 12px; padding: 7px 10px; font-size: 12.5px;"
        )
        label.setMaximumWidth(285)
        if is_user:
            row.addStretch(1)
            row.addWidget(label)
        else:
            row.addWidget(label)
            row.addStretch(1)

        insert_idx = max(0, self._feed_layout.count() - 1)
        self._feed_layout.insertLayout(insert_idx, row)
        self._scroll_to_bottom()
        return label

    def _scroll_to_bottom(self) -> None:
        bar = self._scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _submit_input(self) -> None:
        text = self._input.text().strip()
        if not text:
            return
        self._input.clear()
        self.text_submitted.emit(text)

    def _on_mute_clicked(self) -> None:
        self._muted = not self._muted
        self._mute_btn.setText("Unmute" if self._muted else "Mute")
        self.mute_toggled.emit(self._muted)
