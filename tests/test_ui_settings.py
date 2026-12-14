"""Headless UI and config.toml round-trip tests for Settings & Extensions tab."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from beyond.config import load_config
from beyond.plugins.manifest import discover_manifests
from beyond.ui.config_persist import dumps_toml
from beyond.ui.hud import BeyondHud


def _pump() -> None:
    app = QApplication.instance()
    if app is not None:
        app.processEvents()


def test_settings_tab_persists_vram_speech_and_extensions_round_trip(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "\n".join(
            [
                'name = "Beyond"',
                'vram_profile = "standard"',
                'tts_engine = "auto"',
                'voice = "en-GB-RyanNeural"',
                'tts_rate = "+5%"',
                'stt_size = "small.en"',
                "wake_enabled = true",
                "barge_in_enabled = true",
                "aec_enabled = true",
                "",
                "[apps]",
                'notepad = "notepad"',
                "",
                "[mcp_servers.filesystem]",
                "enabled = false",
                'command = "npx"',
                'args = ["-y", "@modelcontextprotocol/server-filesystem"]',
                "",
                "[mcp_servers.docs]",
                "enabled = true",
                'url = "http://127.0.0.1:8787/mcp"',
            ]
        ),
        encoding="utf-8",
    )

    plugins_dir = tmp_path / "plugins"
    weather_dir = plugins_dir / "weather"
    weather_dir.mkdir(parents=True)
    (weather_dir / "manifest.toml").write_text(
        'name = "weather"\nversion = "1.0.0"\ndescription = "Local weather"\n'
        'permissions = ["web"]\nentrypoint = "weather_mod:register"\nenabled = false\n',
        encoding="utf-8",
    )

    cfg = load_config(config_path=config_path, base_dir=tmp_path)
    backup_dir = tmp_path / "backups"
    saved_events: list[object] = []

    hud = BeyondHud(
        enabled=True,
        title="Beyond",
        config=cfg,
        config_path=config_path,
        plugins_dir=plugins_dir,
        backup_dir=backup_dir,
        on_settings_saved=saved_events.append,
    )
    hud.start()
    try:
        drawer = hud._widget.drawer
        tab = drawer.settings_tab
        drawer._tabs.setCurrentWidget(tab)
        _pump()

        assert tab._vram_combo.currentText() == "standard"
        assert tab._tts_engine_combo.currentText() == "auto"
        assert "weather" in tab._plugin_checks
        assert "filesystem" in tab._mcp_checks
        assert "docs" in tab._mcp_checks

        # Toggle VRAM profile, voice/STT/TTS options, plugin, and MCP servers
        tab._vram_combo.setCurrentText("high-vram")
        tab._tts_engine_combo.setCurrentText("local")
        tab._voice_combo.setEditText("en-US-GuyNeural")
        tab._tts_rate_edit.setText("+10%")
        tab._stt_size_combo.setEditText("medium.en")
        tab._wake_cb.setChecked(False)
        tab._barge_in_cb.setChecked(False)
        tab._aec_cb.setChecked(True)

        tab._plugin_checks["weather"][2].setChecked(True)
        tab._mcp_checks["filesystem"][1].setChecked(True)
        tab._mcp_checks["docs"][1].setChecked(False)

        toggles: list[tuple[str, str, bool]] = []
        tab.extension_toggled.connect(lambda k, n, e: toggles.append((k, n, e)))

        assert tab.save() is True
        _pump()

        assert len(saved_events) == 1
        assert set(toggles) == {
            ("plugin", "weather", True),
            ("mcp", "filesystem", True),
            ("mcp", "docs", False),
        }
        assert "Saved" in tab._status_label.text()

        # Round-trip via beyond.config.load_config & plugin manifest discovery
        reloaded = load_config(config_path=config_path, base_dir=tmp_path)
        assert reloaded.vram_profile == "high-vram"
        assert reloaded.tts_engine == "local"
        assert reloaded.voice == "en-US-GuyNeural"
        assert reloaded.tts_rate == "+10%"
        assert reloaded.stt_size == "medium.en"
        assert reloaded.wake_enabled is False
        assert reloaded.barge_in_enabled is False
        assert reloaded.aec_enabled is True
        assert reloaded.apps["notepad"] == "notepad"
        assert reloaded.mcp_servers["filesystem"]["enabled"] is True
        assert reloaded.mcp_servers["filesystem"]["command"] == "npx"
        assert reloaded.mcp_servers["docs"]["enabled"] is False

        manifests = discover_manifests(plugins_dir)
        assert len(manifests) == 1
        assert manifests[0].name == "weather"
        assert manifests[0].enabled is True

        # Backup created in backup_dir before overwriting config.toml
        assert any(backup_dir.glob("config.*.toml.bak"))
    finally:
        hud.close()
        _pump()


def test_dumps_toml_places_top_level_keys_before_tables() -> None:
    text = dumps_toml(
        {
            "routines": {"focus mode": {"apps": ["vscode"], "say": "Ready"}},
            "name": "Beyond",
            "vram_profile": "high-vram",
            "briefing_times": ["09:00"],
        }
    )
    assert text.index("name =") < text.index("[routines.")
    assert text.index("vram_profile =") < text.index("[routines.")
