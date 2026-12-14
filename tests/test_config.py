"""Tests for beyond.config and package metadata."""

from __future__ import annotations

from pathlib import Path

import pytest

import beyond
from beyond.config import DEFAULT_APPS, BeyondConfig, load_config


def test_package_version() -> None:
    assert beyond.__version__ == "0.2.0"


def test_beyond_config_uses_slots() -> None:
    cfg = BeyondConfig()
    assert hasattr(BeyondConfig, "__slots__")
    with pytest.raises(AttributeError):
        cfg.nonexistent_attr = 123  # type: ignore[attr-defined]


def test_load_config_defaults_without_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    cfg = load_config(base_dir=tmp_path, env={})

    assert cfg.name == "Beyond"
    assert cfg.model == "qwen35-abl-32k"
    assert cfg.model_explicit is False
    assert cfg.embed_model == "qwen3-embedding:0.6b"
    assert cfg.num_ctx == 32768
    assert cfg.keep_alive == "20m"
    assert cfg.max_history == 20
    assert cfg.hotkey == "f9"
    assert cfg.wake_enabled is True
    assert cfg.wake_word == "beyond"
    assert cfg.pill_enabled is True
    assert cfg.routines == {}
    assert cfg.mcp_servers == {}
    assert cfg.voice == "en-GB-RyanNeural"
    assert cfg.tts_rate == "+5%"
    assert cfg.tts_engine == "auto"
    assert cfg.local_tts_model is None
    assert cfg.local_tts_voices is None
    assert cfg.stt_size == "small.en"
    assert cfg.sample_rate == 16000
    assert cfg.speech_rms is None
    assert cfg.vad_model_path is None
    assert cfg.vad_threshold == pytest.approx(0.5)
    assert cfg.top_k_memories == 6
    assert cfg.memory_dedup_threshold == pytest.approx(0.90)
    assert cfg.low_battery_threshold == 20
    assert cfg.high_ram_threshold == 90
    assert cfg.briefing_times == ()
    assert cfg.allowed_search_dirs == (
        fake_home / "Desktop",
        fake_home / "Documents",
        fake_home / "Downloads",
    )
    assert cfg.knowledge_dirs == cfg.allowed_search_dirs
    assert cfg.apps == DEFAULT_APPS
    assert cfg.base_dir == tmp_path.resolve()
    assert cfg.memory_json_path == tmp_path.resolve() / "memory.json"
    assert cfg.memory_db_path == tmp_path.resolve() / "memory.db"
    assert cfg.knowledge_db_path == tmp_path.resolve() / "beyond_knowledge.db"


def test_load_config_from_example_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    example_toml = Path(__file__).resolve().parent.parent / "config.example.toml"

    cfg = load_config(config_path=example_toml, base_dir=tmp_path, env={})

    assert cfg.name == "Beyond"
    assert cfg.model == "qwen35-abl-32k"
    assert cfg.model_explicit is True
    assert cfg.pill_enabled is True
    assert "focus mode" in cfg.routines
    assert cfg.mcp_servers == {}
    assert cfg.low_battery_threshold == 20
    assert cfg.high_ram_threshold == 90
    assert cfg.briefing_times == ()
    assert cfg.speech_rms is None
    assert cfg.tts_engine == "auto"
    assert cfg.local_tts_model is None
    assert cfg.local_tts_voices is None
    assert cfg.vad_model_path is None
    assert cfg.vad_threshold == pytest.approx(0.5)
    assert set(cfg.apps) == {
        "notepad",
        "calculator",
        "paint",
        "file explorer",
        "chrome",
        "edge",
        "vscode",
        "spotify",
    }
    assert cfg.allowed_search_dirs == (
        fake_home / "Desktop",
        fake_home / "Documents",
        fake_home / "Downloads",
    )


def test_load_config_toml_merges_apps_lowercased_and_resolves_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    (tmp_path / "config.toml").write_text(
        """
name = "Jarvis"
model = "qwen3.5:9b"
wake_enabled = false
speech_rms = 0.045
allowed_search_dirs = ["Projects", "Music"]

[apps]
Chrome = "chrome-beta"
"Terminal" = "wt"
""",
        encoding="utf-8",
    )

    cfg = load_config(base_dir=tmp_path, env={})

    assert cfg.name == "Jarvis"
    assert cfg.model == "qwen3.5:9b"
    assert cfg.model_explicit is True
    assert cfg.wake_enabled is False
    assert cfg.speech_rms == pytest.approx(0.045)
    assert cfg.allowed_search_dirs == (fake_home / "Projects", fake_home / "Music")
    assert cfg.knowledge_dirs == cfg.allowed_search_dirs
    assert cfg.apps["chrome"] == "chrome-beta"
    assert cfg.apps["terminal"] == "wt"
    assert cfg.apps["notepad"] == "notepad"


@pytest.mark.parametrize("raw_rms", ["0", "0.0", "-0.25"])
def test_speech_rms_non_positive_becomes_none(tmp_path: Path, raw_rms: str) -> None:
    (tmp_path / "config.toml").write_text(f"speech_rms = {raw_rms}\n", encoding="utf-8")
    cfg_toml = load_config(base_dir=tmp_path, env={})
    assert cfg_toml.speech_rms is None

    cfg_env = load_config(base_dir=tmp_path, env={"BEYOND_SPEECH_RMS": raw_rms})
    assert cfg_env.speech_rms is None


def test_env_overrides_toml_and_defaults(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        """
name = "TomlName"
embed_model = "toml-embed"
num_ctx = 8192
keep_alive = "5m"
max_history = 10
hotkey = "f8"
wake_enabled = false
wake_word = "tomlword"
voice = "en-US-GuyNeural"
tts_rate = "+0%"
stt_size = "tiny.en"
sample_rate = 8000
speech_rms = 0.02
top_k_memories = 3
memory_dedup_threshold = 0.80
low_battery_threshold = 15
high_ram_threshold = 80
briefing_times = ["08:30", " 17:45 "]
""",
        encoding="utf-8",
    )
    custom_db = tmp_path / "data" / "custom.db"
    custom_json = tmp_path / "data" / "custom.json"
    custom_kb_db = tmp_path / "data" / "custom_kb.db"
    env = {
        "BEYOND_NAME": "Nova",
        "BEYOND_MODEL": "custom-qwen",
        "BEYOND_EMBED_MODEL": "nomic-embed-text",
        "BEYOND_NUM_CTX": "16384",
        "BEYOND_KEEP_ALIVE": "45m",
        "BEYOND_MAX_HISTORY": "30",
        "BEYOND_HOTKEY": "f10",
        "BEYOND_WAKE_ENABLED": "true",
        "BEYOND_WAKE_WORD": "nova",
        "BEYOND_VOICE": "en-GB-SoniaNeural",
        "BEYOND_TTS_RATE": "-10%",
        "BEYOND_STT_SIZE": "medium.en",
        "BEYOND_SAMPLE_RATE": "48000",
        "BEYOND_SPEECH_RMS": "0.08",
        "BEYOND_TOP_K_MEMORIES": "9",
        "BEYOND_MEMORY_DEDUP_THRESHOLD": "0.95",
        "BEYOND_LOW_BATTERY_THRESHOLD": "25",
        "BEYOND_HIGH_RAM_THRESHOLD": "95",
        "BEYOND_MEMORY_DB": str(custom_db),
        "BEYOND_MEMORY_JSON": str(custom_json),
        "BEYOND_KNOWLEDGE_DB": str(custom_kb_db),
    }

    cfg = load_config(base_dir=tmp_path, env=env)

    assert cfg.name == "Nova"
    assert cfg.model == "custom-qwen"
    assert cfg.model_explicit is True
    assert cfg.embed_model == "nomic-embed-text"
    assert cfg.num_ctx == 16384
    assert cfg.keep_alive == "45m"
    assert cfg.max_history == 30
    assert cfg.hotkey == "f10"
    assert cfg.wake_enabled is True
    assert cfg.wake_word == "nova"
    assert cfg.voice == "en-GB-SoniaNeural"
    assert cfg.tts_rate == "-10%"
    assert cfg.stt_size == "medium.en"
    assert cfg.sample_rate == 48000
    assert cfg.speech_rms == pytest.approx(0.08)
    assert cfg.top_k_memories == 9
    assert cfg.memory_dedup_threshold == pytest.approx(0.95)
    assert cfg.low_battery_threshold == 25
    assert cfg.high_ram_threshold == 95
    assert cfg.briefing_times == ("08:30", "17:45")
    assert cfg.memory_db_path == custom_db
    assert cfg.memory_json_path == custom_json
    assert cfg.knowledge_db_path == custom_kb_db


def test_empty_beyond_model_env_does_not_mark_explicit(tmp_path: Path) -> None:
    cfg = load_config(base_dir=tmp_path, env={"BEYOND_MODEL": "   "})
    assert cfg.model == "qwen35-abl-32k"
    assert cfg.model_explicit is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", True), ("true", True), ("YES", True), ("on", True), ("0", False), ("false", False), ("No", False), ("OFF", False)],
)
def test_wake_enabled_env_boolean_parsing(tmp_path: Path, raw: str, expected: bool) -> None:
    cfg = load_config(base_dir=tmp_path, env={"BEYOND_WAKE_ENABLED": raw})
    assert cfg.wake_enabled is expected


def test_invalid_wake_enabled_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="BEYOND_WAKE_ENABLED"):
        load_config(base_dir=tmp_path, env={"BEYOND_WAKE_ENABLED": "maybe"})


def test_missing_explicit_config_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "does_not_exist.toml", base_dir=tmp_path, env={})


def test_unknown_toml_key_raises_value_error(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        'name = "Beyond"\nbogus_setting = 123\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bogus_setting"):
        load_config(base_dir=tmp_path, env={})


def test_pill_enabled_and_routines_parsing(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        """
pill_enabled = false

[routines."Focus Mode"]
apps = ["vscode"]
say = "Focus mode on."

[routines."  Morning Brief  "]
say = "Good morning."
""",
        encoding="utf-8",
    )

    cfg = load_config(base_dir=tmp_path, env={})
    assert cfg.pill_enabled is False
    assert cfg.routines == {
        "focus mode": {"apps": ["vscode"], "say": "Focus mode on."},
        "morning brief": {"say": "Good morning."},
    }

    cfg_env = load_config(base_dir=tmp_path, env={"BEYOND_PILL_ENABLED": "true"})
    assert cfg_env.pill_enabled is True


def test_invalid_routines_table_raises_value_error(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text('routines = "invalid"\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[routines\]"):
        load_config(base_dir=tmp_path, env={})

    (tmp_path / "config.toml").write_text('[routines]\nbad = "not-a-table"\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[routines\.bad\]"):
        load_config(base_dir=tmp_path, env={})


def test_invalid_briefing_times_raises_value_error(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text('briefing_times = "09:00"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="briefing_times"):
        load_config(base_dir=tmp_path, env={})


def test_knowledge_dirs_toml_override_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    (tmp_path / "config.toml").write_text(
        'allowed_search_dirs = ["Desktop"]\nknowledge_dirs = ["Notes", "Research"]\n',
        encoding="utf-8",
    )
    cfg = load_config(base_dir=tmp_path, env={})
    assert cfg.allowed_search_dirs == (fake_home / "Desktop",)
    assert cfg.knowledge_dirs == (fake_home / "Notes", fake_home / "Research")

    (tmp_path / "config.toml").write_text('knowledge_dirs = "Notes"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="knowledge_dirs"):
        load_config(base_dir=tmp_path, env={})


def test_mcp_servers_parsing_and_validation(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        """
[mcp_servers.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "C:/Docs"]
enabled = true

[mcp_servers.disabled_srv]
command = "python"
enabled = false
""",
        encoding="utf-8",
    )
    cfg = load_config(base_dir=tmp_path, env={})
    assert cfg.mcp_servers == {
        "filesystem": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:/Docs"],
            "enabled": True,
        },
        "disabled_srv": {
            "command": "python",
            "enabled": False,
        },
    }

    (tmp_path / "config.toml").write_text('mcp_servers = "invalid"\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[mcp_servers\]"):
        load_config(base_dir=tmp_path, env={})

    (tmp_path / "config.toml").write_text(
        '[mcp_servers]\nbad = "not-a-table"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"\[mcp_servers\.bad\]"):
        load_config(base_dir=tmp_path, env={})


def test_tts_engine_and_vad_settings_toml_and_env_overrides(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        """
tts_engine = "EDGE"
local_tts_model = "models/kokoro.onnx"
local_tts_voices = "models/voices.bin"
vad_model_path = "models/silero_vad.onnx"
vad_threshold = 0.65
""",
        encoding="utf-8",
    )
    cfg = load_config(base_dir=tmp_path, env={})
    resolved_base = tmp_path.resolve()
    assert cfg.tts_engine == "edge"
    assert cfg.local_tts_model == resolved_base / "models" / "kokoro.onnx"
    assert cfg.local_tts_voices == resolved_base / "models" / "voices.bin"
    assert cfg.vad_model_path == resolved_base / "models" / "silero_vad.onnx"
    assert cfg.vad_threshold == pytest.approx(0.65)

    abs_model = tmp_path.resolve() / "abs" / "kokoro.onnx"
    abs_voices = tmp_path.resolve() / "abs" / "voices.bin"
    abs_vad = tmp_path.resolve() / "abs" / "vad.onnx"
    cfg_env = load_config(
        base_dir=tmp_path,
        env={
            "BEYOND_TTS_ENGINE": "local",
            "BEYOND_LOCAL_TTS_MODEL": str(abs_model),
            "BEYOND_LOCAL_TTS_VOICES": str(abs_voices),
            "BEYOND_VAD_MODEL": str(abs_vad),
            "BEYOND_VAD_THRESHOLD": "0.35",
        },
    )
    assert cfg_env.tts_engine == "local"
    assert cfg_env.local_tts_model == abs_model
    assert cfg_env.local_tts_voices == abs_voices
    assert cfg_env.vad_model_path == abs_vad
    assert cfg_env.vad_threshold == pytest.approx(0.35)


@pytest.mark.parametrize("engine", ["auto", "local", "edge", "sapi"])
def test_valid_tts_engines(tmp_path: Path, engine: str) -> None:
    cfg = load_config(base_dir=tmp_path, env={"BEYOND_TTS_ENGINE": engine})
    assert cfg.tts_engine == engine


def test_invalid_tts_engine_and_vad_threshold_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="BEYOND_TTS_ENGINE"):
        load_config(base_dir=tmp_path, env={"BEYOND_TTS_ENGINE": "piper"})

    (tmp_path / "config.toml").write_text('tts_engine = "invalid"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="tts_engine"):
        load_config(base_dir=tmp_path, env={})

    (tmp_path / "config.toml").write_text("vad_threshold = 1.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vad_threshold"):
        load_config(base_dir=tmp_path, env={})

    (tmp_path / "config.toml").unlink()
    with pytest.raises(ValueError, match="BEYOND_VAD_THRESHOLD"):
        load_config(base_dir=tmp_path, env={"BEYOND_VAD_THRESHOLD": "-0.1"})
