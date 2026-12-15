"""Settings & Extensions tab for the Beyond TranscriptDrawer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from beyond.ui.config_persist import (
    discover_plugins, load_raw_toml, save_config_updates, set_plugin_enabled,
)
from beyond.ui.theme import DEFAULT_ORB_ACCENT, HUD_BORDER, HUD_MUTED, HUD_SURFACE

_VRAM_PROFILES = ("standard", "high-vram")
_TTS_ENGINES = ("auto", "local", "edge", "sapi")
_VOICE_PRESETS = ("en-GB-RyanNeural", "en-US-GuyNeural", "en-GB-SoniaNeural", "en-US-JennyNeural")
_STT_SIZES = ("tiny.en", "base.en", "small.en", "medium.en", "large-v3")
_ORB_ACCENTS = (DEFAULT_ORB_ACCENT, "#10b981", "#06b6d4", "#f59e0b", "#ff2a1f")

__all__ = ["SettingsExtensionsTab"]


def _card(title: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setStyleSheet(
        f"QFrame {{ background-color: {HUD_SURFACE}; border: 1px solid {HUD_BORDER}; border-radius: 10px; }}"
    )
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(8, 6, 8, 6)
    layout.setSpacing(6)
    lbl = QLabel(title)
    lbl.setStyleSheet("font-weight: 600; font-size: 12px;")
    layout.addWidget(lbl)
    return frame, layout


def _add_buddy_row(form: QFormLayout, text: str, widget: QWidget) -> None:
    lbl = QLabel(text)
    lbl.setBuddy(widget)
    form.addRow(lbl, widget)


def _set_combo_value(combo: QComboBox, value: str) -> None:
    text = str(value).strip()
    if not text:
        return
    idx = combo.findText(text)
    if idx >= 0:
        combo.setCurrentIndex(idx)
    elif combo.isEditable():
        combo.setEditText(text)
    else:
        combo.addItem(text)
        combo.setCurrentIndex(combo.count() - 1)


class SettingsExtensionsTab(QWidget):
    """Controls for VRAM profile, voice/STT/TTS settings, Plugins, and MCP servers."""

    settings_saved = Signal(object)
    extension_toggled = Signal(str, str, bool)
    orb_accent_changed = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        config: Any = None,
        config_path: Path | None = None,
        plugins_dir: Path | None = None,
        backup_dir: Path | None = None,
        on_saved: Callable[[Any], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._config_path = Path(config_path) if config_path is not None else None
        self._plugins_dir = Path(plugins_dir) if plugins_dir is not None else None
        self._backup_dir = Path(backup_dir) if backup_dir is not None else None
        self._on_saved = on_saved
        self._plugin_checks: dict[str, tuple[Path, bool, QCheckBox]] = {}
        self._mcp_checks: dict[str, tuple[bool, QCheckBox]] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 6, 4, 4)
        root.setSpacing(6)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        container = QWidget()
        body = QVBoxLayout(container)
        body.setContentsMargins(2, 2, 2, 2)
        body.setSpacing(8)
        scroll.setWidget(container)
        root.addWidget(scroll, stretch=1)

        perf_card, perf_layout = _card("Model & Speech")
        form = QFormLayout()
        form.setSpacing(5)
        self._vram_combo = QComboBox(perf_card)
        self._vram_combo.setAccessibleName("VRAM Profile")
        self._vram_combo.addItems(list(_VRAM_PROFILES))
        _add_buddy_row(form, "VRAM Profile", self._vram_combo)

        self._tts_engine_combo = QComboBox(perf_card)
        self._tts_engine_combo.setAccessibleName("TTS Engine")
        self._tts_engine_combo.addItems(list(_TTS_ENGINES))
        _add_buddy_row(form, "TTS Engine", self._tts_engine_combo)

        self._voice_combo = QComboBox(perf_card)
        self._voice_combo.setAccessibleName("Voice")
        self._voice_combo.setEditable(True)
        self._voice_combo.addItems(list(_VOICE_PRESETS))
        _add_buddy_row(form, "Voice", self._voice_combo)

        self._tts_rate_edit = QLineEdit("+5%", perf_card)
        self._tts_rate_edit.setAccessibleName("TTS Rate")
        _add_buddy_row(form, "TTS Rate", self._tts_rate_edit)

        self._stt_size_combo = QComboBox(perf_card)
        self._stt_size_combo.setAccessibleName("STT Size")
        self._stt_size_combo.setEditable(True)
        self._stt_size_combo.addItems(list(_STT_SIZES))
        _add_buddy_row(form, "STT Size", self._stt_size_combo)

        self._orb_accent_combo = QComboBox(perf_card)
        self._orb_accent_combo.setAccessibleName("Orb Accent")
        self._orb_accent_combo.setEditable(True)
        self._orb_accent_combo.addItems(list(_ORB_ACCENTS))
        self._orb_accent_combo.currentTextChanged.connect(self.orb_accent_changed.emit)
        _add_buddy_row(form, "Orb Accent", self._orb_accent_combo)
        perf_layout.addLayout(form)

        self._wake_cb = QCheckBox("Wake Word Enabled", perf_card)
        self._barge_in_cb = QCheckBox("Voice Barge-in", perf_card)
        self._aec_cb = QCheckBox("Acoustic Echo Cancellation (AEC)", perf_card)
        perf_layout.addWidget(self._wake_cb)
        perf_layout.addWidget(self._barge_in_cb)
        perf_layout.addWidget(self._aec_cb)
        body.addWidget(perf_card)

        plug_card, self._plugins_layout = _card("Plugins")
        body.addWidget(plug_card)

        mcp_card, self._mcp_layout = _card("MCP Servers")
        body.addWidget(mcp_card)
        body.addStretch(1)

        footer = QHBoxLayout()
        self._status_label = QLabel("Ready", self)
        self._status_label.setStyleSheet(f"color: {HUD_MUTED}; font-size: 11px;")
        footer.addWidget(self._status_label, stretch=1)

        self._refresh_btn = QPushButton("Reload", self)
        self._refresh_btn.clicked.connect(self.refresh)
        footer.addWidget(self._refresh_btn)

        self._save_btn = QPushButton("Save", self)
        self._save_btn.setObjectName("ApproveBtn")
        self._save_btn.clicked.connect(self.save)
        footer.addWidget(self._save_btn)
        root.addLayout(footer)

        self.refresh()

    def set_sources(
        self,
        *,
        config: Any = None,
        config_path: Path | None = None,
        plugins_dir: Path | None = None,
        backup_dir: Path | None = None,
        on_saved: Callable[[Any], None] | None = None,
    ) -> None:
        """Bind runtime config, config.toml path, and plugins directory."""
        if config is not None:
            self._config = config
        if config_path is not None:
            self._config_path = Path(config_path)
        if plugins_dir is not None:
            self._plugins_dir = Path(plugins_dir)
        if backup_dir is not None:
            self._backup_dir = Path(backup_dir)
        if on_saved is not None:
            self._on_saved = on_saved
        self.refresh()

    def _effective_plugins_dir(self) -> Path | None:
        if self._plugins_dir is not None:
            return self._plugins_dir
        base = getattr(self._config, "base_dir", None)
        return Path(base) / "plugins" if base is not None else None

    def refresh(self) -> None:
        """Populate form fields and discovered extensions from config and disk."""
        raw = load_raw_toml(self._config_path)
        cfg = self._config
        _set_combo_value(self._vram_combo, str(raw.get("vram_profile", getattr(cfg, "vram_profile", "standard"))))
        _set_combo_value(self._tts_engine_combo, str(raw.get("tts_engine", getattr(cfg, "tts_engine", "auto"))))
        _set_combo_value(self._voice_combo, str(raw.get("voice", getattr(cfg, "voice", "en-GB-RyanNeural"))))
        self._tts_rate_edit.setText(str(raw.get("tts_rate", getattr(cfg, "tts_rate", "+5%"))))
        _set_combo_value(self._stt_size_combo, str(raw.get("stt_size", getattr(cfg, "stt_size", "small.en"))))
        _set_combo_value(self._orb_accent_combo, str(raw.get("orb_accent", getattr(cfg, "orb_accent", DEFAULT_ORB_ACCENT))))
        self._wake_cb.setChecked(bool(raw.get("wake_enabled", getattr(cfg, "wake_enabled", True))))
        self._barge_in_cb.setChecked(bool(raw.get("barge_in_enabled", getattr(cfg, "barge_in_enabled", True))))
        self._aec_cb.setChecked(bool(raw.get("aec_enabled", getattr(cfg, "aec_enabled", True))))

        self._refresh_plugins()
        self._refresh_mcp(raw)

    def _clear_section(self, layout: QVBoxLayout) -> None:
        while layout.count() > 1:
            item = layout.takeAt(1)
            if item and item.widget() is not None:
                item.widget().deleteLater()

    def _refresh_plugins(self) -> None:
        self._clear_section(self._plugins_layout)
        self._plugin_checks.clear()
        discovered = discover_plugins(self._effective_plugins_dir())
        if not discovered:
            empty = QLabel("No plugins discovered.")
            empty.setStyleSheet(f"color: {HUD_MUTED}; font-size: 11px;")
            self._plugins_layout.addWidget(empty)
            return
        for manifest_path, manifest in discovered:
            cb = QCheckBox(f"{manifest.name} (v{manifest.version})")
            cb.setChecked(manifest.enabled)
            if manifest.description:
                cb.setToolTip(manifest.description)
            self._plugins_layout.addWidget(cb)
            self._plugin_checks[manifest.name] = (manifest_path, manifest.enabled, cb)

    def _refresh_mcp(self, raw_toml: dict[str, Any]) -> None:
        self._clear_section(self._mcp_layout)
        self._mcp_checks.clear()
        cfg_servers = getattr(self._config, "mcp_servers", None) or {}
        raw_servers = raw_toml.get("mcp_servers") if isinstance(raw_toml.get("mcp_servers"), dict) else {}
        merged = {**cfg_servers, **raw_servers}
        if not merged:
            empty = QLabel("No MCP servers configured.")
            empty.setStyleSheet(f"color: {HUD_MUTED}; font-size: 11px;")
            self._mcp_layout.addWidget(empty)
            return
        for name in sorted(merged):
            entry = merged[name]
            if not isinstance(entry, dict):
                continue
            enabled = bool(entry.get("enabled", True))
            detail = str(entry.get("url") or entry.get("command") or "stdio")
            label = f"{name} ({detail})"
            short = label if len(label) <= 42 else f"{label[:39]}..."
            cb = QCheckBox(short)
            cb.setToolTip(label)
            cb.setAccessibleName(label)
            cb.setChecked(enabled)
            self._mcp_layout.addWidget(cb)
            self._mcp_checks[name] = (enabled, cb)

    def save(self) -> bool:
        """Persist settings and extension toggles to ``config.toml`` and manifests."""
        updates: dict[str, Any] = {
            "vram_profile": self._vram_combo.currentText().strip() or "standard",
            "tts_engine": self._tts_engine_combo.currentText().strip() or "auto",
            "voice": self._voice_combo.currentText().strip() or "en-GB-RyanNeural",
            "tts_rate": self._tts_rate_edit.text().strip() or "+5%",
            "stt_size": self._stt_size_combo.currentText().strip() or "small.en",
            "orb_accent": self._orb_accent_combo.currentText().strip() or DEFAULT_ORB_ACCENT,
            "wake_enabled": self._wake_cb.isChecked(),
            "barge_in_enabled": self._barge_in_cb.isChecked(),
            "aec_enabled": self._aec_cb.isChecked(),
        }
        mcp_toggles = {name: cb.isChecked() for name, (_prev, cb) in self._mcp_checks.items()}
        try:
            if self._config_path is not None:
                save_config_updates(
                    self._config_path,
                    updates,
                    mcp_toggles=mcp_toggles,
                    backup_dir=self._backup_dir,
                )
            for name, (manifest_path, prev, cb) in self._plugin_checks.items():
                cur = cb.isChecked()
                if cur != prev:
                    set_plugin_enabled(manifest_path, cur, backup_dir=self._backup_dir)
                    self._plugin_checks[name] = (manifest_path, cur, cb)
                    self.extension_toggled.emit("plugin", name, cur)
            for name, (prev, cb) in self._mcp_checks.items():
                cur = cb.isChecked()
                if cur != prev:
                    self._mcp_checks[name] = (cur, cb)
                    self.extension_toggled.emit("mcp", name, cur)
        except Exception as exc:
            self._status_label.setText(f"Save failed: {exc}")
            return False

        if self._config is not None:
            for key, val in updates.items():
                if hasattr(self._config, key):
                    setattr(self._config, key, val)
            cfg_mcp = getattr(self._config, "mcp_servers", None)
            if isinstance(cfg_mcp, dict):
                for name, enabled in mcp_toggles.items():
                    if isinstance(cfg_mcp.get(name), dict):
                        cfg_mcp[name]["enabled"] = enabled

        if self._on_saved is not None:
            self._on_saved(self._config)
        self.settings_saved.emit(self._config)
        self._status_label.setText("Saved settings to config.toml")
        return True
