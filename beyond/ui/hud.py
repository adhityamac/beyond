"""Main PySide6 Floating Overlay HUD controller and window for Beyond."""

from __future__ import annotations

import logging
from pathlib import Path
import signal
import threading
from typing import Any, Callable

from PySide6.QtWidgets import QApplication

from beyond.ui.hud_widget import INTERRUPTIBLE_STATES, _HudBridge, _HudWidget
from beyond.ui.theme import STATE_STYLES

logger = logging.getLogger(__name__)


class BeyondHud:
    """Thread-safe PySide6 Floating HUD controller with headless fallback."""

    def __init__(
        self,
        on_interrupt: Callable[[], None] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_confirm: Callable[[bool], None] | None = None,
        on_mute: Callable[[bool], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        enabled: bool = True,
        title: str = "Beyond",
        job_manager: Any = None,
        audit_logger: Any = None,
        backup_dir: Path | None = None,
        search_root: Path | None = None,
        config: Any = None,
        config_path: Path | None = None,
        plugins_dir: Path | None = None,
        on_settings_saved: Callable[[Any], None] | None = None,
    ) -> None:
        self._on_interrupt = on_interrupt
        self._on_text = on_text
        self._on_confirm = on_confirm
        self._on_mute = on_mute
        self._on_stop = on_stop
        self._enabled = bool(enabled)
        self._title = title
        self._job_manager = job_manager
        self._audit_logger = audit_logger
        self._backup_dir = Path(backup_dir) if backup_dir is not None else None
        self._search_root = Path(search_root) if search_root is not None else None
        self._config = config
        self._config_path = Path(config_path) if config_path is not None else None
        self._plugins_dir = Path(plugins_dir) if plugins_dir is not None else None
        self._on_settings_saved = on_settings_saved

        self._lock = threading.Lock()
        self._state = "idle"
        self._visible = True
        self._expanded = False
        self._muted = False
        self._closed = False
        self._app: QApplication | None = None
        self._widget: _HudWidget | None = None
        self._bridge: _HudBridge | None = None

    def start(self) -> None:
        """Initialize the Qt application and HUD window on the current thread."""
        if not self._enabled or self._closed or self._widget is not None:
            return
        try:
            app = QApplication.instance()
            if app is None:
                app = QApplication([])
                app.setQuitOnLastWindowClosed(False)
            self._app = app  # type: ignore[assignment]
            self._bridge = _HudBridge()
            self._widget = _HudWidget(self)

            self._bridge.state_signal.connect(lambda s: self._widget.apply_state(s, self._title))
            self._bridge.visible_signal.connect(self._apply_visible)
            self._bridge.level_signal.connect(self._widget.waveform.set_level)
            self._bridge.token_signal.connect(self._widget.drawer.append_token)
            self._bridge.confirm_show_signal.connect(self._on_confirm_show)
            self._bridge.confirm_hide_signal.connect(self._widget.drawer.confirm_card.clear_prompt)
            self._bridge.expand_signal.connect(self._set_expanded_ui)
            self._bridge.mute_signal.connect(self._widget.drawer.set_muted)
            self._bridge.close_signal.connect(self._close_ui)

            self._widget.drawer.configure_sources(
                job_manager=self._job_manager,
                audit_logger=self._audit_logger,
                backup_dir=self._backup_dir,
                search_root=self._search_root,
                config=self._config,
                config_path=self._config_path,
                plugins_dir=self._plugins_dir,
                on_settings_saved=self._on_settings_saved,
            )
            self._widget.drawer.set_muted(self._muted)

            self._widget.drawer.text_submitted.connect(self._handle_text)
            self._widget.drawer.confirmation_decided.connect(self._handle_confirm)
            self._widget.drawer.stop_clicked.connect(self._trigger_stop)
            self._widget.drawer.mute_toggled.connect(self._handle_mute)

            self._widget.apply_state(self._state, self._title)
            if self._visible:
                self._widget.show()
        except Exception as exc:
            logger.warning("PySide6 HUD unavailable (%s); falling back to headless.", exc)
            self._enabled = False
            self._widget = None
            self._bridge = None

    def exec_loop(self) -> int:
        """Run the Qt main event loop until closed, exiting cleanly on SIGINT."""
        if not self._enabled or self._app is None:
            return 0
        is_main = threading.current_thread() is threading.main_thread()
        prev_sigint = signal.getsignal(signal.SIGINT) if is_main else None
        if is_main:
            def _on_sigint(_signum: int, _frame: Any) -> None:
                self.close()

            signal.signal(signal.SIGINT, _on_sigint)
        try:
            return int(self._app.exec())
        finally:
            if is_main and prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)

    def current_state(self) -> str:
        with self._lock:
            return self._state

    def is_visible(self) -> bool:
        with self._lock:
            return self._visible

    def is_expanded(self) -> bool:
        with self._lock:
            return self._expanded

    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if self._bridge is not None:
            self._bridge.mute_signal.emit(bool(muted))

    def set_on_mute(self, callback: Callable[[bool], None] | None) -> None:
        self._on_mute = callback

    def configure_drawer(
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
        if job_manager is not None:
            self._job_manager = job_manager
        if audit_logger is not None:
            self._audit_logger = audit_logger
        if backup_dir is not None:
            self._backup_dir = Path(backup_dir)
        if search_root is not None:
            self._search_root = Path(search_root)
        if config is not None:
            self._config = config
        if config_path is not None:
            self._config_path = Path(config_path)
        if plugins_dir is not None:
            self._plugins_dir = Path(plugins_dir)
        if on_settings_saved is not None:
            self._on_settings_saved = on_settings_saved
        if self._widget is not None:
            self._widget.drawer.configure_sources(
                job_manager=self._job_manager,
                audit_logger=self._audit_logger,
                backup_dir=self._backup_dir,
                search_root=self._search_root,
                config=self._config,
                config_path=self._config_path,
                plugins_dir=self._plugins_dir,
                on_settings_saved=self._on_settings_saved,
            )

    def set_state(self, state: str) -> None:
        normalized = str(state or "idle").strip().lower()
        if normalized not in STATE_STYLES:
            normalized = "idle"
        with self._lock:
            self._state = normalized
        if self._bridge is not None:
            self._bridge.state_signal.emit(normalized)

    def set_visible(self, visible: bool) -> None:
        with self._lock:
            self._visible = bool(visible)
        if self._bridge is not None:
            self._bridge.visible_signal.emit(bool(visible))

    def set_expanded(self, expanded: bool) -> None:
        with self._lock:
            self._expanded = bool(expanded)
        if self._bridge is not None:
            self._bridge.expand_signal.emit(bool(expanded))

    def push_level(self, level: float) -> None:
        if self._bridge is not None:
            self._bridge.level_signal.emit(max(0.0, min(1.0, float(level))))

    def push_token(self, text: str, role: str = "assistant", done: bool = False) -> None:
        if self._bridge is not None:
            self._bridge.token_signal.emit(text, role, done)

    def push_partial(self, text: str) -> None:
        """Push a live partial STT user utterance preview into the drawer."""
        self.push_token(text, role="user", done=False)

    def show_confirmation(self, tool_name: str, args_summary: str, timeout_s: float = 20.0) -> None:
        if self._bridge is not None:
            self._bridge.confirm_show_signal.emit(tool_name, args_summary, float(timeout_s))

    def hide_confirmation(self) -> None:
        if self._bridge is not None:
            self._bridge.confirm_hide_signal.emit()

    def close(self) -> None:
        with self._lock:
            self._closed = True
        if self._bridge is not None:
            self._bridge.close_signal.emit()

    def _apply_visible(self, visible: bool) -> None:
        if self._widget is not None:
            self._widget.setVisible(visible)

    def _set_expanded_ui(self, expanded: bool) -> None:
        if self._widget is not None:
            self._widget.set_expanded(expanded)

    def _on_confirm_show(self, tool_name: str, args_summary: str, timeout_s: float) -> None:
        if self._widget is not None:
            self._widget.set_expanded(True)
            self._widget.drawer.confirm_card.show_prompt(tool_name, args_summary, timeout_s)

    def _close_ui(self) -> None:
        if self._widget is not None:
            self._widget.waveform.stop()
            self._widget.close()
        if self._app is not None:
            self._app.quit()

    def _handle_text(self, text: str) -> None:
        if self._on_text is not None:
            self._on_text(text)

    def _handle_confirm(self, approved: bool) -> None:
        if self._on_confirm is not None:
            self._on_confirm(approved)

    def _handle_mute(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if self._on_mute is not None:
            self._on_mute(bool(muted))

    def _trigger_interrupt(self) -> None:
        if self._on_interrupt is not None:
            self._on_interrupt()

    def _trigger_stop(self) -> None:
        if self._on_stop is not None:
            self._on_stop()
        elif self._on_interrupt is not None:
            self._on_interrupt()
