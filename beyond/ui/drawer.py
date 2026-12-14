"""Expandable tabbed chat, Jobs & Undo, and quick input drawer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from beyond.ui.confirm_card import ConfirmationCard
from beyond.ui.jobs_tab import JobsUndoTab
from beyond.ui.settings_tab import SettingsExtensionsTab
from beyond.ui.theme import HUD_BORDER, HUD_BOT_BUBBLE, HUD_MUTED, HUD_USER_BUBBLE


def _bubble_style(is_user: bool, *, partial: bool = False) -> str:
    bg = HUD_USER_BUBBLE if is_user else HUD_BOT_BUBBLE
    if partial:
        return (
            f"background-color: {bg}; border: 1px dashed {HUD_BORDER}; "
            f"color: {HUD_MUTED}; font-style: italic; "
            "border-radius: 12px; padding: 7px 10px; font-size: 12.5px;"
        )
    return f"background-color: {bg}; border-radius: 12px; padding: 7px 10px; font-size: 12.5px;"


class TranscriptDrawer(QWidget):
    """Tabbed conversation, Jobs & Undo, and confirmation drawer."""

    text_submitted = Signal(str)
    confirmation_decided = Signal(bool)
    stop_clicked = Signal()
    mute_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._muted = False
        self._active_bot_label: QLabel | None = None
        self._active_user_label: QLabel | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 4, 10, 10)
        root.setSpacing(6)

        self._tabs = QTabWidget(self)
        root.addWidget(self._tabs, stretch=1)

        chat_page = QWidget(self._tabs)
        chat_layout = QVBoxLayout(chat_page)
        chat_layout.setContentsMargins(6, 6, 6, 6)
        chat_layout.setSpacing(8)

        self.confirm_card = ConfirmationCard(chat_page)
        self.confirm_card.decided.connect(self.confirmation_decided.emit)
        chat_layout.addWidget(self.confirm_card)

        self._scroll = QScrollArea(chat_page)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._feed_container = QWidget()
        self._feed_layout = QVBoxLayout(self._feed_container)
        self._feed_layout.setContentsMargins(2, 4, 2, 4)
        self._feed_layout.setSpacing(6)
        self._feed_layout.addStretch(1)

        self._scroll.setWidget(self._feed_container)
        chat_layout.addWidget(self._scroll, stretch=1)

        input_row = QHBoxLayout()
        input_row.setSpacing(6)

        self._input = QLineEdit(chat_page)
        self._input.setPlaceholderText("Ask Beyond anything...")
        self._input.returnPressed.connect(self._submit_input)
        input_row.addWidget(self._input, stretch=1)

        self._send_btn = QPushButton("Send", chat_page)
        self._send_btn.clicked.connect(self._submit_input)
        input_row.addWidget(self._send_btn)

        self._mute_btn = QPushButton("Mute", chat_page)
        self._mute_btn.setCheckable(True)
        self._mute_btn.clicked.connect(self._on_mute_clicked)
        input_row.addWidget(self._mute_btn)

        self._stop_btn = QPushButton("Stop", chat_page)
        self._stop_btn.clicked.connect(self.stop_clicked.emit)
        input_row.addWidget(self._stop_btn)

        chat_layout.addLayout(input_row)
        self._tabs.addTab(chat_page, "Chat")

        self.jobs_tab = JobsUndoTab(self._tabs)
        self._tabs.addTab(self.jobs_tab, "Jobs & Undo")
        self.settings_tab = SettingsExtensionsTab(self._tabs)
        self._tabs.addTab(self.settings_tab, "Settings")
        self._tabs.currentChanged.connect(self._on_tab_changed)

    def configure_sources(
        self,
        *,
        job_manager: Any = None,
        audit_logger: Any = None,
        backup_dir: Path | None = None,
        search_root: Path | None = None,
        config: Any = None,
        config_path: Path | None = None,
        plugins_dir: Path | None = None,
        on_settings_saved: Callable[[Any], None] | None = None,
    ) -> None:
        """Bind backing stores to the Jobs & Undo and Settings tabs."""
        self.jobs_tab.set_sources(
            job_manager=job_manager,
            audit_logger=audit_logger,
            backup_dir=backup_dir,
            search_root=search_root,
        )
        self.settings_tab.set_sources(
            config=config,
            config_path=config_path,
            plugins_dir=plugins_dir,
            backup_dir=backup_dir,
            on_saved=on_settings_saved,
        )

    def is_muted(self) -> bool:
        """Return whether the drawer mic-mute toggle is active."""
        return self._muted

    def set_muted(self, muted: bool) -> None:
        """Synchronize mute button UI state without re-emitting ``mute_toggled``."""
        state = bool(muted)
        self._muted = state
        self._mute_btn.blockSignals(True)
        self._mute_btn.setChecked(state)
        self._mute_btn.setText("Unmute" if state else "Mute")
        self._mute_btn.blockSignals(False)

    def append_token(self, text: str, role: str = "assistant", done: bool = False) -> None:
        """Append a live partial/final user utterance or streaming assistant token."""
        if role == "user":
            self._active_bot_label = None
            clean = text.strip()
            if not done:
                if clean:
                    if self._active_user_label is None:
                        self._active_user_label = self._add_bubble(clean, is_user=True, partial=True)
                    else:
                        self._active_user_label.setText(clean)
                    self._scroll_to_bottom()
                return
            if self._active_user_label is not None:
                if clean:
                    self._active_user_label.setText(clean)
                    self._active_user_label.setStyleSheet(_bubble_style(True, partial=False))
                else:
                    self._active_user_label.hide()
                    self._active_user_label.deleteLater()
                self._active_user_label = None
                self._scroll_to_bottom()
                return
            if clean:
                self._add_bubble(clean, is_user=True, partial=False)
            return

        self._active_user_label = None
        if text:
            if self._active_bot_label is None:
                self._active_bot_label = self._add_bubble(text, is_user=False)
            else:
                self._active_bot_label.setText(self._active_bot_label.text() + text)
            self._scroll_to_bottom()
        if done:
            self._active_bot_label = None

    def _add_bubble(self, text: str, is_user: bool, *, partial: bool = False) -> QLabel:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setStyleSheet(_bubble_style(is_user, partial=partial))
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
        self._mute_btn.setChecked(self._muted)
        self.mute_toggled.emit(self._muted)

    def _on_tab_changed(self, index: int) -> None:
        widget = self._tabs.widget(index)
        if widget is self.jobs_tab:
            self.jobs_tab.refresh()
        elif widget is self.settings_tab:
            self.settings_tab.refresh()
