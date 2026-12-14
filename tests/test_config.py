"""Tests for beyond.config and package metadata."""

from __future__ import annotations

from pathlib import Path

import pytest

import beyond
from beyond.config import DEFAULT_APPS, BeyondConfig, load_config


def test_package_version_and_slots() -> None:
    assert beyond.__version__ == "0.2.0"
    cfg = BeyondConfig()
    assert hasattr(BeyondConfig, "__slots__")
    with pytest.raises(AttributeError):
        cfg.nonexistent_attr = 123  # type: ignore[attr-defined]


def test_load_config_defaults_without_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    cfg = load_config(base_dir=tmp_path, env={})

    assert (cfg.name, cfg.model, cfg.model_explicit) == ("Beyond", "qwen35-abl-32k", False)
    assert (cfg.heavy_model, cfg.vram_profile) == ("", "standard")
    assert (cfg.barge_in_enabled, cfg.aec_enabled) == (True, True)
    assert (cfg.embed_model, cfg.num_ctx, cfg.keep_alive, cfg.max_history) == ("qwen3-embedding:0.6b", 32768, "20m", 20)
    assert (cfg.hotkey, cfg.wake_enabled, cfg.wake_word, cfg.pill_enabled) == ("f9", True, "beyond", True)
    assert (cfg.routines, cfg.mcp_servers) == ({}, {})
    assert (cfg.voice, cfg.tts_rate, cfg.tts_engine) == ("en-GB-RyanNeural", "+5%", "auto")
    assert (cfg.local_tts_model, cfg.local_tts_voices, cfg.vad_model_path) == (None, None, None)
    assert (cfg.stt_size, cfg.sample_rate, cfg.speech_rms) == ("small.en", 16000, None)
    assert cfg.vad_threshold == pytest.approx(0.5)
    assert cfg.top_k_memories == 6
    assert cfg.memory_dedup_threshold == pytest.approx(0.90)
    assert (cfg.low_battery_threshold, cfg.high_ram_threshold, cfg.briefing_times) == (20, 90, ())
    expected_dirs = (fake_home / "Desktop", fake_home / "Documents", fake_home / "Downloads")
    assert cfg.allowed_search_dirs == expected_dirs
    assert cfg.knowledge_dirs == expected_dirs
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

    assert (cfg.name, cfg.model, cfg.model_explicit) == ("Beyond", "qwen35-abl-32k", True)
    assert (cfg.heavy_model, cfg.vram_profile) == ("", "standard")
    assert (cfg.barge_in_enabled, cfg.aec_enabled, cfg.pill_enabled) == (True, True, True)
    assert "focus mode" in cfg.routines
    assert cfg.mcp_servers == {}
    assert (cfg.low_battery_threshold, cfg.high_ram_threshold, cfg.briefing_times) == (20, 90, ())
    assert (cfg.speech_rms, cfg.tts_engine, cfg.local_tts_model, cfg.local_tts_voices, cfg.vad_model_path) == (None, "auto", None, None, None)
    assert cfg.vad_threshold == pytest.approx(0.5)
    assert set(cfg.apps) == set(DEFAULT_APPS)
    assert cfg.allowed_search_dirs == (fake_home / "Desktop", fake_home / "Documents", fake_home / "Downloads")


def test_load_config_toml_merges_apps_and_resolves_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    (tmp_path / "config.toml").write_text(
        'name = "Jarvis"\nmodel = "qwen3.5:9b"\nwake_enabled = false\nspeech_rms = 0.045\n'
        'allowed_search_dirs = ["Projects", "Music"]\n[apps]\nChrome = "chrome-beta"\n"Terminal" = "wt"\n',
        encoding="utf-8",
    )
    cfg = load_config(base_dir=tmp_path, env={})
    assert (cfg.name, cfg.model, cfg.model_explicit, cfg.wake_enabled) == ("Jarvis", "qwen3.5:9b", True, False)
    assert cfg.speech_rms == pytest.approx(0.045)
    assert cfg.allowed_search_dirs == (fake_home / "Projects", fake_home / "Music")
    assert cfg.knowledge_dirs == cfg.allowed_search_dirs
    assert (cfg.apps["chrome"], cfg.apps["terminal"], cfg.apps["notepad"]) == ("chrome-beta", "wt", "notepad")


@pytest.mark.parametrize("raw_rms", ["0", "0.0", "-0.25"])
def test_speech_rms_non_positive_becomes_none(tmp_path: Path, raw_rms: str) -> None:
    (tmp_path / "config.toml").write_text(f"speech_rms = {raw_rms}\n", encoding="utf-8")
    assert load_config(base_dir=tmp_path, env={}).speech_rms is None
    assert load_config(base_dir=tmp_path, env={"BEYOND_SPEECH_RMS": raw_rms}).speech_rms is None


def test_env_overrides_toml_and_defaults(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        'name = "TomlName"\nheavy_model = "toml-heavy"\nvram_profile = "standard"\n'
        'embed_model = "toml-embed"\nnum_ctx = 8192\nkeep_alive = "5m"\nmax_history = 10\n'
        'hotkey = "f8"\nwake_enabled = false\nwake_word = "tomlword"\n'
        'barge_in_enabled = false\naec_enabled = false\nvoice = "en-US-GuyNeural"\n'
        'tts_rate = "+0%"\nstt_size = "tiny.en"\nsample_rate = 8000\nspeech_rms = 0.02\n'
        'top_k_memories = 3\nmemory_dedup_threshold = 0.80\nlow_battery_threshold = 15\n'
        'high_ram_threshold = 80\nbriefing_times = ["08:30", " 17:45 "]\n',
        encoding="utf-8",
    )
    custom_db, custom_json, custom_kb_db = tmp_path / "d/c.db", tmp_path / "d/c.json", tmp_path / "d/kb.db"
    env = {
        "BEYOND_NAME": "Nova", "BEYOND_MODEL": "custom-qwen", "BEYOND_HEAVY_MODEL": "qwen3:32b",
        "BEYOND_VRAM_PROFILE": "HIGH-VRAM", "BEYOND_EMBED_MODEL": "nomic-embed-text", "BEYOND_NUM_CTX": "16384",
        "BEYOND_KEEP_ALIVE": "45m", "BEYOND_MAX_HISTORY": "30", "BEYOND_HOTKEY": "f10",
        "BEYOND_WAKE_ENABLED": "true", "BEYOND_WAKE_WORD": "nova", "BEYOND_BARGE_IN_ENABLED": "true",
        "BEYOND_AEC_ENABLED": "true", "BEYOND_VOICE": "en-GB-SoniaNeural", "BEYOND_TTS_RATE": "-10%",
        "BEYOND_STT_SIZE": "medium.en", "BEYOND_SAMPLE_RATE": "48000", "BEYOND_SPEECH_RMS": "0.08",
        "BEYOND_TOP_K_MEMORIES": "9", "BEYOND_MEMORY_DEDUP_THRESHOLD": "0.95",
        "BEYOND_LOW_BATTERY_THRESHOLD": "25", "BEYOND_HIGH_RAM_THRESHOLD": "95",
        "BEYOND_MEMORY_DB": str(custom_db), "BEYOND_MEMORY_JSON": str(custom_json), "BEYOND_KNOWLEDGE_DB": str(custom_kb_db),
    }
    cfg = load_config(base_dir=tmp_path, env=env)
    assert (cfg.name, cfg.model, cfg.model_explicit, cfg.heavy_model, cfg.vram_profile) == ("Nova", "custom-qwen", True, "qwen3:32b", "high-vram")
    assert (cfg.embed_model, cfg.num_ctx, cfg.keep_alive, cfg.max_history, cfg.hotkey) == ("nomic-embed-text", 16384, "45m", 30, "f10")
    assert (cfg.wake_enabled, cfg.wake_word, cfg.barge_in_enabled, cfg.aec_enabled) == (True, "nova", True, True)
    assert (cfg.voice, cfg.tts_rate, cfg.stt_size, cfg.sample_rate) == ("en-GB-SoniaNeural", "-10%", "medium.en", 48000)
    assert (cfg.speech_rms, cfg.top_k_memories, cfg.memory_dedup_threshold) == (pytest.approx(0.08), 9, pytest.approx(0.95))
    assert (cfg.low_battery_threshold, cfg.high_ram_threshold, cfg.briefing_times) == (25, 95, ("08:30", "17:45"))
    assert (cfg.memory_db_path, cfg.memory_json_path, cfg.knowledge_db_path) == (custom_db, custom_json, custom_kb_db)


def test_empty_beyond_model_env_does_not_mark_explicit(tmp_path: Path) -> None:
    cfg = load_config(base_dir=tmp_path, env={"BEYOND_MODEL": "   "})
    assert (cfg.model, cfg.model_explicit) == ("qwen35-abl-32k", False)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", True), ("true", True), ("YES", True), ("on", True), ("0", False), ("false", False), ("No", False), ("OFF", False)],
)
def test_wake_enabled_env_boolean_parsing(tmp_path: Path, raw: str, expected: bool) -> None:
    assert load_config(base_dir=tmp_path, env={"BEYOND_WAKE_ENABLED": raw}).wake_enabled is expected


def test_invalid_bool_and_toml_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="BEYOND_WAKE_ENABLED"):
        load_config(base_dir=tmp_path, env={"BEYOND_WAKE_ENABLED": "maybe"})
    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "does_not_exist.toml", base_dir=tmp_path, env={})
    (tmp_path / "config.toml").write_text('name = "Beyond"\nbogus_setting = 123\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bogus_setting"):
        load_config(base_dir=tmp_path, env={})


def test_pill_enabled_and_routines_parsing(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        'pill_enabled = false\n[routines."Focus Mode"]\napps = ["vscode"]\nsay = "Focus mode on."\n'
        '[routines."  Morning Brief  "]\nsay = "Good morning."\n',
        encoding="utf-8",
    )
    cfg = load_config(base_dir=tmp_path, env={})
    assert cfg.pill_enabled is False
    assert cfg.routines == {"focus mode": {"apps": ["vscode"], "say": "Focus mode on."}, "morning brief": {"say": "Good morning."}}
    assert load_config(base_dir=tmp_path, env={"BEYOND_PILL_ENABLED": "true"}).pill_enabled is True


def test_invalid_routines_and_briefing_times_raise(tmp_path: Path) -> None:
    for toml_text, match in [
        ('routines = "invalid"\n', r"\[routines\]"),
        ('[routines]\nbad = "not-a-table"\n', r"\[routines\.bad\]"),
        ('briefing_times = "09:00"\n', "briefing_times"),
    ]:
        (tmp_path / "config.toml").write_text(toml_text, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_config(base_dir=tmp_path, env={})


def test_knowledge_dirs_and_mcp_servers_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    (tmp_path / "config.toml").write_text(
        'allowed_search_dirs = ["Desktop"]\nknowledge_dirs = ["Notes", "Research"]\n'
        '[mcp_servers.filesystem]\ncommand = "npx"\nenabled = true\n'
        '[mcp_servers.disabled_srv]\ncommand = "python"\nenabled = false\n',
        encoding="utf-8",
    )
    cfg = load_config(base_dir=tmp_path, env={})
    assert cfg.allowed_search_dirs == (fake_home / "Desktop",)
    assert cfg.knowledge_dirs == (fake_home / "Notes", fake_home / "Research")
    assert cfg.mcp_servers["filesystem"]["command"] == "npx"
    assert cfg.mcp_servers["disabled_srv"]["enabled"] is False

    for bad_toml, pattern in [
        ('knowledge_dirs = "Notes"\n', "knowledge_dirs"),
        ('mcp_servers = "invalid"\n', r"\[mcp_servers\]"),
        ('[mcp_servers]\nbad = "not-a-table"\n', r"\[mcp_servers\.bad\]"),
    ]:
        (tmp_path / "config.toml").write_text(bad_toml, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_config(base_dir=tmp_path, env={})


def test_tts_engine_and_vad_settings_overrides(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        'tts_engine = "EDGE"\nlocal_tts_model = "models/kokoro.onnx"\nlocal_tts_voices = "models/voices.bin"\n'
        'vad_model_path = "models/silero_vad.onnx"\nvad_threshold = 0.65\n',
        encoding="utf-8",
    )
    cfg = load_config(base_dir=tmp_path, env={})
    base = tmp_path.resolve()
    assert (cfg.tts_engine, cfg.local_tts_model, cfg.local_tts_voices, cfg.vad_model_path) == (
        "edge", base / "models/kokoro.onnx", base / "models/voices.bin", base / "models/silero_vad.onnx"
    )
    assert cfg.vad_threshold == pytest.approx(0.65)

    abs_m, abs_v, abs_vad = base / "abs/k.onnx", base / "abs/v.bin", base / "abs/vad.onnx"
    cfg_env = load_config(
        base_dir=tmp_path,
        env={"BEYOND_TTS_ENGINE": "local", "BEYOND_LOCAL_TTS_MODEL": str(abs_m), "BEYOND_LOCAL_TTS_VOICES": str(abs_v),
             "BEYOND_VAD_MODEL": str(abs_vad), "BEYOND_VAD_THRESHOLD": "0.35"},
    )
    assert (cfg_env.tts_engine, cfg_env.local_tts_model, cfg_env.local_tts_voices, cfg_env.vad_model_path) == ("local", abs_m, abs_v, abs_vad)
    assert cfg_env.vad_threshold == pytest.approx(0.35)


@pytest.mark.parametrize("engine", ["auto", "local", "edge", "sapi"])
def test_valid_tts_engines(tmp_path: Path, engine: str) -> None:
    assert load_config(base_dir=tmp_path, env={"BEYOND_TTS_ENGINE": engine}).tts_engine == engine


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


def test_vram_profile_heavy_model_and_barge_in_toml_and_env(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        'vram_profile = "High-VRAM"\nheavy_model = "qwen3:32b"\nbarge_in_enabled = false\naec_enabled = false\n',
        encoding="utf-8",
    )
    cfg = load_config(base_dir=tmp_path, env={})
    assert (cfg.vram_profile, cfg.heavy_model, cfg.barge_in_enabled, cfg.aec_enabled) == ("high-vram", "qwen3:32b", False, False)

    cfg_env = load_config(
        base_dir=tmp_path,
        env={"BEYOND_VRAM_PROFILE": "standard", "BEYOND_HEAVY_MODEL": "qwen3:14b", "BEYOND_BARGE_IN_ENABLED": "yes", "BEYOND_AEC_ENABLED": "1"},
    )
    assert (cfg_env.vram_profile, cfg_env.heavy_model, cfg_env.barge_in_enabled, cfg_env.aec_enabled) == ("standard", "qwen3:14b", True, True)

    with pytest.raises(ValueError, match="BEYOND_VRAM_PROFILE"):
        load_config(base_dir=tmp_path, env={"BEYOND_VRAM_PROFILE": "ultra"})
    (tmp_path / "config.toml").write_text('vram_profile = "low"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="vram_profile"):
        load_config(base_dir=tmp_path, env={})
