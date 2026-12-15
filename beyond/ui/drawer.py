"""Expandable tabbed chat, Jobs & Undo, and quick input drawer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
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
from beyond.ui.theme import HUD_BORDER, HUD_BOT_BUBBLE, HUD_MUTED, HUD_TEXT, HUD_USER_BUBBLE


def _mic_icon(*, muted: bool = False) -> QIcon:
    dpr = 2.0
    pix = QPixmap(int(20 * dpr), int(20 * dpr))
    pix.setDevicePixelRatio(dpr)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    fg = "#ffffff" if muted else "#0f172a"
    pen = QPen(QColor(fg), 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawRoundedRect(7, 3, 6, 9, 3, 3)
    p.drawArc(5, 7, 10, 8, 180 * 16, 180 * 16)
    p.drawLine(10, 15, 10, 18)
    p.drawLine(7, 18, 13, 18)
    if muted:
        p.drawLine(4, 16, 16, 4)
    p.end()
    return QIcon(pix)


def _bubble_style(is_user: bool, *, partial: bool = False) -> str:
    bg = HUD_USER_BUBBLE if is_user else HUD_BOT_BUBBLE
    border = "rgba(59, 130, 246, 65)" if is_user else "rgba(15, 23, 42, 16)"
    if partial:
        return (
            f"background-color: {bg}; border: 1px dashed {HUD_BORDER}; "
            f"color: {HUD_MUTED}; font-style: italic; "
            "border-radius: 14px; padding: 8px 12px; font-size: 12.5px;"
        )
    return (
        f"background-color: {bg}; border: 1px solid {border}; color: {HUD_TEXT}; "
        "border-radius: 14px; padding: 8px 12px; font-size: 12.5px;"
    )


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
        self._last_user_final: str | None = None
        self._pending_bot_text: list[str] = []
        self._scroll_pending = False
        self._flush_timer = QTimer(self)
        self._flush_timer.setInterval(33)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.timeout.connect(self._flush_bot_tokens)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 2, 12, 12)
        root.setSpacing(6)

        self._tabs = QTabWidget(self)
        self._tabs.setAccessibleName("Beyond HUD sections")
        root.addWidget(self._tabs, stretch=1)

        chat_page = QWidget(self._tabs)
        chat_layout = QVBoxLayout(chat_page)
        chat_layout.setContentsMargins(4, 4, 4, 2)
        chat_layout.setSpacing(8)

        self.confirm_card = ConfirmationCard(chat_page)
        self.confirm_card.decided.connect(self.confirmation_decided.emit)
        chat_layout.addWidget(self.confirm_card)

        self._empty_hint = QLabel("Ask Beyond anything — by voice or text.", chat_page)
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setStyleSheet(f"color: {HUD_MUTED}; font-size: 12.5px; padding: 4px 20px;")
        chat_layout.addWidget(self._empty_hint)

        self._scroll = QScrollArea(chat_page)
        self._scroll.setAccessibleName("Conversation transcript")
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.viewport().setAutoFillBackground(False)
        self._scroll.viewport().setStyleSheet("background: transparent;")

        self._feed_container = QWidget()
        self._feed_container.setAutoFillBackground(False)
        self._feed_container.setStyleSheet("background: transparent;")
        self._feed_layout = QVBoxLayout(self._feed_container)
        self._feed_layout.setContentsMargins(2, 4, 2, 4)
        self._feed_layout.setSpacing(8)
        self._feed_layout.addStretch(1)

        self._scroll.setWidget(self._feed_container)
        chat_layout.addWidget(self._scroll, stretch=1)

        composer = QFrame(chat_page)
        composer.setObjectName("ChatComposerCard")
        composer_col = QVBoxLayout(composer)
        composer_col.setContentsMargins(14, 10, 10, 8)
        composer_col.setSpacing(6)

        self._input = QLineEdit(composer)
        self._input.setObjectName("ChatPillInput")
        self._input.setAccessibleName("Message Beyond")
        self._input.setPlaceholderText("Ask anything...")
        self._input.returnPressed.connect(self._submit_input)
        composer_col.addWidget(self._input)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)

        self._stop_btn = QPushButton("Stop", composer)
        self._stop_btn.setObjectName("ChatActionBtn")
        self._stop_btn.setMinimumHeight(28)
        self._stop_btn.setAccessibleName("Stop current response")
        self._stop_btn.setToolTip("Stop current response")
        self._stop_btn.clicked.connect(self.stop_clicked.emit)
        btn_row.addWidget(self._stop_btn)

        btn_row.addStretch(1)

        self._mute_btn = QPushButton("Mute", composer)
        self._mute_btn.setObjectName("ChatMicBtn")
        self._mute_btn.setFixedSize(32, 32)
        self._mute_btn.setIcon(_mic_icon(muted=False))
        self._mute_btn.setIconSize(QSize(17, 17))
        self._mute_btn.setCheckable(True)
        self._mute_btn.setAccessibleName("Mute microphone")
        self._mute_btn.setToolTip("Mute / Unmute mic")
        self._mute_btn.clicked.connect(self._on_mute_clicked)
        btn_row.addWidget(self._mute_btn)

        self._send_btn = QPushButton("↑", composer)
        self._send_btn.setObjectName("ChatSendBtn")
        self._send_btn.setFixedSize(32, 32)
        self._send_btn.setAccessibleName("Send message")
        self._send_btn.setToolTip("Send message")
        self._send_btn.clicked.connect(self._submit_input)
        btn_row.addWidget(self._send_btn)

        composer_col.addLayout(btn_row)
        chat_layout.addWidget(composer)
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
        self._mute_btn.setAccessibleName("Unmute microphone" if state else "Mute microphone")
        self._mute_btn.setIcon(_mic_icon(muted=state))
        self._mute_btn.blockSignals(False)

    def append_token(self, text: str, role: str = "assistant", done: bool = False) -> None:
        """Append a live partial/final user utterance or streaming assistant token."""
        if text.strip():
            self._empty_hint.hide()
        if role == "user":
            self._active_bot_label = None
            clean = text.strip()
            if not done:
                self._last_user_final = None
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
                    self._last_user_final = clean
                else:
                    self._active_user_label.hide()
                    self._active_user_label.deleteLater()
                self._active_user_label = None
                self._scroll_to_bottom()
                return
            if clean and clean != self._last_user_final:
                self._last_user_final = clean
                self._add_bubble(clean, is_user=True, partial=False)
            return

        self._active_user_label = None
        self._last_user_final = None
        if text:
            self._pending_bot_text.append(text)
            if not done and not self._flush_timer.isActive():
                self._flush_timer.start()
        if done:
            self._flush_timer.stop()
            self._flush_bot_tokens()
            self._active_bot_label = None

    def _flush_bot_tokens(self) -> None:
        if not self._pending_bot_text:
            return
        chunk = "".join(self._pending_bot_text)
        self._pending_bot_text.clear()
        if self._active_bot_label is None:
            self._active_bot_label = self._add_bubble(chunk, is_user=False)
        else:
            self._active_bot_label.setText(self._active_bot_label.text() + chunk)
        self._scroll_to_bottom()

    def _add_bubble(self, text: str, is_user: bool, *, partial: bool = False) -> QLabel:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        label.setStyleSheet(_bubble_style(is_user, partial=partial))
        max_w = max(200, int(self.width() * 0.72)) if self.width() > 0 else 285
        label.setMaximumWidth(max_w)
        if is_user:
            row.addStretch(1)
            row.addWidget(label)
        else:
            row.addWidget(label)
            row.addStretch(1)

        insert_idx = max(0, self._feed_layout.count() - 1)
        self._feed_layout.insertLayout(insert_idx, row)
        if self._feed_layout.count() > 101:
            oldest = self._feed_layout.takeAt(0)
            if oldest is not None:
                while oldest.count():
                    child = oldest.takeAt(0)
                    if child and child.widget() is not None:
                        child.widget().deleteLater()
        self._scroll_to_bottom()
        return label

    def _scroll_to_bottom(self) -> None:
        if self._scroll_pending:
            return
        self._scroll_pending = True
        QTimer.singleShot(0, self._apply_scroll_to_bottom)

    def _apply_scroll_to_bottom(self) -> None:
        self._scroll_pending = False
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
        self._mute_btn.setAccessibleName("Unmute microphone" if self._muted else "Mute microphone")
        self._mute_btn.setIcon(_mic_icon(muted=self._muted))
        self._mute_btn.setChecked(self._muted)
        self.mute_toggled.emit(self._muted)

    def _on_tab_changed(self, index: int) -> None:
        widget = self._tabs.widget(index)
        if widget is self.jobs_tab:
            self.jobs_tab.refresh()
