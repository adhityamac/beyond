"""Configuration loading and defaults for Beyond."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_APPS",
    "DEFAULT_SEARCH_DIRS",
    "BeyondConfig",
    "load_config",
]

DEFAULT_APPS: dict[str, str] = {
    "notepad": "notepad",
    "calculator": "calc",
    "paint": "mspaint",
    "file explorer": "explorer",
    "chrome": "chrome",
    "edge": "msedge",
    "vscode": "code",
    "spotify": "spotify",
}

DEFAULT_SEARCH_DIRS: tuple[str, ...] = ("Desktop", "Documents", "Downloads")

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})
_VALID_TTS_ENGINES = frozenset({"auto", "local", "edge", "sapi"})
_KNOWN_TOP_LEVEL_KEYS = frozenset(
    {
        "name",
        "model",
        "embed_model",
        "num_ctx",
        "keep_alive",
        "max_history",
        "max_tool_rounds",
        "hotkey",
        "wake_enabled",
        "wake_word",
        "pill_enabled",
        "tray_enabled",
        "voice",
        "tts_rate",
        "tts_engine",
        "local_tts_model",
        "local_tts_voices",
        "stt_size",
        "sample_rate",
        "speech_rms",
        "vad_model_path",
        "vad_threshold",
        "top_k_memories",
        "memory_dedup_threshold",
        "low_battery_threshold",
        "high_ram_threshold",
        "briefing_times",
        "allowed_search_dirs",
        "knowledge_dirs",
        "memory_db",
        "memory_json",
        "knowledge_db",
        "apps",
        "routines",
        "mcp_servers",
    }
)


def _default_base_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_search_dirs(raw_dirs: tuple[str, ...] | list[str]) -> tuple[Path, ...]:
    home = Path.home()
    return tuple(home / str(entry) for entry in raw_dirs if str(entry).strip())


def _parse_bool(value: Any, *, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _TRUE_STRINGS:
            return True
        if norm in _FALSE_STRINGS:
            return False
    raise ValueError(f"Invalid boolean value for {key}: {value!r}")


def _parse_positive_int(value: Any, *, key: str) -> int:
    num = int(value)
    if num < 1:
        raise ValueError(f"{key} must be a positive integer, got {value!r}")
    return num


def _parse_speech_rms(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        norm = value.strip().lower()
        if not norm or norm == "none":
            return None
    num = float(value)
    return num if num > 0.0 else None


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else base_dir / p


def _parse_optional_path(value: Any, base_dir: Path) -> Path | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw or raw.lower() == "none":
        return None
    return _resolve_path(raw, base_dir)


def _parse_tts_engine(value: Any, *, key: str) -> str:
    norm = str(value).strip().lower()
    if norm not in _VALID_TTS_ENGINES:
        allowed = ", ".join(sorted(_VALID_TTS_ENGINES))
        raise ValueError(f"Invalid {key}: {value!r} (expected one of: {allowed})")
    return norm


def _parse_vad_threshold(value: Any, *, key: str) -> float:
    num = float(value)
    if not 0.0 <= num <= 1.0:
        raise ValueError(f"{key} must be between 0.0 and 1.0, got {value!r}")
    return num


@dataclass(slots=True)
class BeyondConfig:
    """Runtime configuration for Beyond."""

    name: str = "Beyond"
    model: str = "qwen35-abl-32k"
    model_explicit: bool = False
    embed_model: str = "qwen3-embedding:0.6b"
    num_ctx: int = 32768
    keep_alive: str = "20m"
    max_history: int = 20
    max_tool_rounds: int = 10
    hotkey: str = "f9"
    wake_enabled: bool = True
    wake_word: str = "beyond"
    pill_enabled: bool = True
    tray_enabled: bool = True
    voice: str = "en-GB-RyanNeural"
    tts_rate: str = "+5%"
    tts_engine: str = "auto"
    local_tts_model: Path | None = None
    local_tts_voices: Path | None = None
    stt_size: str = "small.en"
    sample_rate: int = 16000
    speech_rms: float | None = None
    vad_model_path: Path | None = None
    vad_threshold: float = 0.5
    top_k_memories: int = 6
    memory_dedup_threshold: float = 0.90
    low_battery_threshold: int = 20
    high_ram_threshold: int = 90
    briefing_times: tuple[str, ...] = ()
    allowed_search_dirs: tuple[Path, ...] = field(
        default_factory=lambda: _resolve_search_dirs(DEFAULT_SEARCH_DIRS)
    )
    knowledge_dirs: tuple[Path, ...] = field(
        default_factory=lambda: _resolve_search_dirs(DEFAULT_SEARCH_DIRS)
    )
    apps: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_APPS))
    routines: dict[str, dict[str, Any]] = field(default_factory=dict)
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    base_dir: Path = field(default_factory=_default_base_dir)
    memory_json_path: Path = field(
        default_factory=lambda: _default_base_dir() / "memory.json"
    )
    memory_db_path: Path = field(
        default_factory=lambda: _default_base_dir() / "memory.db"
    )
    knowledge_db_path: Path = field(
        default_factory=lambda: _default_base_dir() / "beyond_knowledge.db"
    )


def load_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> BeyondConfig:
    """Load configuration from defaults, optional TOML file, and BEYOND_* env vars.

    Precedence: defaults < config.toml < BEYOND_* environment variables.
    """
    resolved_base = (
        Path(base_dir).resolve() if base_dir is not None else _default_base_dir()
    )
    env_map = os.environ if env is None else env

    toml_data: dict[str, Any] = {}
    if config_path is not None:
        cfg_file = _resolve_path(config_path, resolved_base)
        if not cfg_file.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_file}")
        with cfg_file.open("rb") as fh:
            toml_data = tomllib.load(fh)
    else:
        default_toml = resolved_base / "config.toml"
        if default_toml.exists():
            with default_toml.open("rb") as fh:
                toml_data = tomllib.load(fh)

    unknown_keys = sorted(set(toml_data.keys()) - _KNOWN_TOP_LEVEL_KEYS)
    if unknown_keys:
        raise ValueError(
            f"Unknown configuration key(s) in config.toml: {', '.join(unknown_keys)}"
        )

    cfg = BeyondConfig(
        base_dir=resolved_base,
        memory_json_path=resolved_base / "memory.json",
        memory_db_path=resolved_base / "memory.db",
        knowledge_db_path=resolved_base / "beyond_knowledge.db",
    )

    # Apply TOML values over defaults.
    if "name" in toml_data:
        cfg.name = str(toml_data["name"])
    if "model" in toml_data and str(toml_data["model"]).strip():
        cfg.model = str(toml_data["model"]).strip()
        cfg.model_explicit = True
    if "embed_model" in toml_data:
        cfg.embed_model = str(toml_data["embed_model"])
    if "num_ctx" in toml_data:
        cfg.num_ctx = int(toml_data["num_ctx"])
    if "keep_alive" in toml_data:
        cfg.keep_alive = str(toml_data["keep_alive"])
    if "max_history" in toml_data:
        cfg.max_history = int(toml_data["max_history"])
    if "max_tool_rounds" in toml_data:
        cfg.max_tool_rounds = _parse_positive_int(
            toml_data["max_tool_rounds"], key="max_tool_rounds"
        )
    if "hotkey" in toml_data:
        cfg.hotkey = str(toml_data["hotkey"])
    if "wake_enabled" in toml_data:
        cfg.wake_enabled = _parse_bool(toml_data["wake_enabled"], key="wake_enabled")
    if "wake_word" in toml_data:
        cfg.wake_word = str(toml_data["wake_word"])
    if "pill_enabled" in toml_data:
        cfg.pill_enabled = _parse_bool(toml_data["pill_enabled"], key="pill_enabled")
    if "tray_enabled" in toml_data:
        cfg.tray_enabled = _parse_bool(toml_data["tray_enabled"], key="tray_enabled")
    if "voice" in toml_data:
        cfg.voice = str(toml_data["voice"])
    if "tts_rate" in toml_data:
        cfg.tts_rate = str(toml_data["tts_rate"])
    if "tts_engine" in toml_data:
        cfg.tts_engine = _parse_tts_engine(toml_data["tts_engine"], key="tts_engine")
    if "local_tts_model" in toml_data:
        cfg.local_tts_model = _parse_optional_path(
            toml_data["local_tts_model"], resolved_base
        )
    if "local_tts_voices" in toml_data:
        cfg.local_tts_voices = _parse_optional_path(
            toml_data["local_tts_voices"], resolved_base
        )
    if "stt_size" in toml_data:
        cfg.stt_size = str(toml_data["stt_size"])
    if "sample_rate" in toml_data:
        cfg.sample_rate = int(toml_data["sample_rate"])
    if "speech_rms" in toml_data:
        cfg.speech_rms = _parse_speech_rms(toml_data["speech_rms"])
    if "vad_model_path" in toml_data:
        cfg.vad_model_path = _parse_optional_path(
            toml_data["vad_model_path"], resolved_base
        )
    if "vad_threshold" in toml_data:
        cfg.vad_threshold = _parse_vad_threshold(
            toml_data["vad_threshold"], key="vad_threshold"
        )
    if "top_k_memories" in toml_data:
        cfg.top_k_memories = int(toml_data["top_k_memories"])
    if "memory_dedup_threshold" in toml_data:
        cfg.memory_dedup_threshold = float(toml_data["memory_dedup_threshold"])
    if "low_battery_threshold" in toml_data:
        cfg.low_battery_threshold = int(toml_data["low_battery_threshold"])
    if "high_ram_threshold" in toml_data:
        cfg.high_ram_threshold = int(toml_data["high_ram_threshold"])
    if "briefing_times" in toml_data:
        raw_times = toml_data["briefing_times"]
        if not isinstance(raw_times, list):
            raise ValueError("briefing_times must be a list of strings")
        cfg.briefing_times = tuple(str(t).strip() for t in raw_times if str(t).strip())
    if "allowed_search_dirs" in toml_data:
        raw_dirs = toml_data["allowed_search_dirs"]
        if not isinstance(raw_dirs, list):
            raise ValueError("allowed_search_dirs must be a list of strings")
        cfg.allowed_search_dirs = _resolve_search_dirs(raw_dirs)
    if "knowledge_dirs" in toml_data:
        raw_kdirs = toml_data["knowledge_dirs"]
        if not isinstance(raw_kdirs, list):
            raise ValueError("knowledge_dirs must be a list of strings")
        cfg.knowledge_dirs = _resolve_search_dirs(raw_kdirs)
    else:
        cfg.knowledge_dirs = cfg.allowed_search_dirs
    if "memory_db" in toml_data:
        cfg.memory_db_path = _resolve_path(str(toml_data["memory_db"]), resolved_base)
    if "memory_json" in toml_data:
        cfg.memory_json_path = _resolve_path(
            str(toml_data["memory_json"]), resolved_base
        )
    if "knowledge_db" in toml_data:
        cfg.knowledge_db_path = _resolve_path(
            str(toml_data["knowledge_db"]), resolved_base
        )

    raw_apps = toml_data.get("apps")
    if raw_apps is not None:
        if not isinstance(raw_apps, Mapping):
            raise ValueError("[apps] in config.toml must be a table")
        merged_apps = dict(DEFAULT_APPS)
        for app_name, target in raw_apps.items():
            merged_apps[str(app_name).lower().strip()] = str(target)
        cfg.apps = merged_apps

    raw_routines = toml_data.get("routines")
    if raw_routines is not None:
        if not isinstance(raw_routines, Mapping):
            raise ValueError("[routines] in config.toml must be a table")
        parsed_routines: dict[str, dict[str, Any]] = {}
        for routine_name, spec in raw_routines.items():
            if not isinstance(spec, Mapping):
                raise ValueError(f"[routines.{routine_name}] in config.toml must be a table")
            norm_name = str(routine_name).lower().strip()
            if norm_name:
                parsed_routines[norm_name] = dict(spec)
        cfg.routines = parsed_routines

    raw_mcp_servers = toml_data.get("mcp_servers")
    if raw_mcp_servers is not None:
        if not isinstance(raw_mcp_servers, Mapping):
            raise ValueError("[mcp_servers] in config.toml must be a table")
        parsed_mcp_servers: dict[str, dict[str, Any]] = {}
        for server_name, spec in raw_mcp_servers.items():
            if not isinstance(spec, Mapping):
                raise ValueError(
                    f"[mcp_servers.{server_name}] in config.toml must be a table"
                )
            norm_name = str(server_name).strip()
            if norm_name:
                parsed_mcp_servers[norm_name] = dict(spec)
        cfg.mcp_servers = parsed_mcp_servers

    # Apply BEYOND_* environment overrides.
    if "BEYOND_NAME" in env_map and env_map["BEYOND_NAME"].strip():
        cfg.name = env_map["BEYOND_NAME"].strip()
    if "BEYOND_MODEL" in env_map and env_map["BEYOND_MODEL"].strip():
        cfg.model = env_map["BEYOND_MODEL"].strip()
        cfg.model_explicit = True
    if "BEYOND_EMBED_MODEL" in env_map and env_map["BEYOND_EMBED_MODEL"].strip():
        cfg.embed_model = env_map["BEYOND_EMBED_MODEL"].strip()
    if "BEYOND_NUM_CTX" in env_map and env_map["BEYOND_NUM_CTX"].strip():
        cfg.num_ctx = int(env_map["BEYOND_NUM_CTX"])
    if "BEYOND_KEEP_ALIVE" in env_map and env_map["BEYOND_KEEP_ALIVE"].strip():
        cfg.keep_alive = env_map["BEYOND_KEEP_ALIVE"].strip()
    if "BEYOND_MAX_HISTORY" in env_map and env_map["BEYOND_MAX_HISTORY"].strip():
        cfg.max_history = int(env_map["BEYOND_MAX_HISTORY"])
    if (
        "BEYOND_MAX_TOOL_ROUNDS" in env_map
        and env_map["BEYOND_MAX_TOOL_ROUNDS"].strip()
    ):
        cfg.max_tool_rounds = _parse_positive_int(
            env_map["BEYOND_MAX_TOOL_ROUNDS"], key="BEYOND_MAX_TOOL_ROUNDS"
        )
    if "BEYOND_HOTKEY" in env_map and env_map["BEYOND_HOTKEY"].strip():
        cfg.hotkey = env_map["BEYOND_HOTKEY"].strip()
    if "BEYOND_WAKE_ENABLED" in env_map and env_map["BEYOND_WAKE_ENABLED"].strip():
        cfg.wake_enabled = _parse_bool(
            env_map["BEYOND_WAKE_ENABLED"], key="BEYOND_WAKE_ENABLED"
        )
    if "BEYOND_WAKE_WORD" in env_map and env_map["BEYOND_WAKE_WORD"].strip():
        cfg.wake_word = env_map["BEYOND_WAKE_WORD"].strip()
    if "BEYOND_PILL_ENABLED" in env_map and env_map["BEYOND_PILL_ENABLED"].strip():
        cfg.pill_enabled = _parse_bool(
            env_map["BEYOND_PILL_ENABLED"], key="BEYOND_PILL_ENABLED"
        )
    if "BEYOND_TRAY_ENABLED" in env_map and env_map["BEYOND_TRAY_ENABLED"].strip():
        cfg.tray_enabled = _parse_bool(
            env_map["BEYOND_TRAY_ENABLED"], key="BEYOND_TRAY_ENABLED"
        )
    if "BEYOND_VOICE" in env_map and env_map["BEYOND_VOICE"].strip():
        cfg.voice = env_map["BEYOND_VOICE"].strip()
    if "BEYOND_TTS_RATE" in env_map and env_map["BEYOND_TTS_RATE"].strip():
        cfg.tts_rate = env_map["BEYOND_TTS_RATE"].strip()
    if "BEYOND_TTS_ENGINE" in env_map and env_map["BEYOND_TTS_ENGINE"].strip():
        cfg.tts_engine = _parse_tts_engine(
            env_map["BEYOND_TTS_ENGINE"], key="BEYOND_TTS_ENGINE"
        )
    if (
        "BEYOND_LOCAL_TTS_MODEL" in env_map
        and env_map["BEYOND_LOCAL_TTS_MODEL"].strip()
    ):
        cfg.local_tts_model = _parse_optional_path(
            env_map["BEYOND_LOCAL_TTS_MODEL"], resolved_base
        )
    if (
        "BEYOND_LOCAL_TTS_VOICES" in env_map
        and env_map["BEYOND_LOCAL_TTS_VOICES"].strip()
    ):
        cfg.local_tts_voices = _parse_optional_path(
            env_map["BEYOND_LOCAL_TTS_VOICES"], resolved_base
        )
    if "BEYOND_STT_SIZE" in env_map and env_map["BEYOND_STT_SIZE"].strip():
        cfg.stt_size = env_map["BEYOND_STT_SIZE"].strip()
    if "BEYOND_SAMPLE_RATE" in env_map and env_map["BEYOND_SAMPLE_RATE"].strip():
        cfg.sample_rate = int(env_map["BEYOND_SAMPLE_RATE"])
    if "BEYOND_SPEECH_RMS" in env_map and env_map["BEYOND_SPEECH_RMS"].strip():
        cfg.speech_rms = _parse_speech_rms(env_map["BEYOND_SPEECH_RMS"])
    if "BEYOND_VAD_MODEL" in env_map and env_map["BEYOND_VAD_MODEL"].strip():
        cfg.vad_model_path = _parse_optional_path(
            env_map["BEYOND_VAD_MODEL"], resolved_base
        )
    if "BEYOND_VAD_THRESHOLD" in env_map and env_map["BEYOND_VAD_THRESHOLD"].strip():
        cfg.vad_threshold = _parse_vad_threshold(
            env_map["BEYOND_VAD_THRESHOLD"], key="BEYOND_VAD_THRESHOLD"
        )
    if "BEYOND_TOP_K_MEMORIES" in env_map and env_map["BEYOND_TOP_K_MEMORIES"].strip():
        cfg.top_k_memories = int(env_map["BEYOND_TOP_K_MEMORIES"])
    if (
        "BEYOND_MEMORY_DEDUP_THRESHOLD" in env_map
        and env_map["BEYOND_MEMORY_DEDUP_THRESHOLD"].strip()
    ):
        cfg.memory_dedup_threshold = float(env_map["BEYOND_MEMORY_DEDUP_THRESHOLD"])
    if (
        "BEYOND_LOW_BATTERY_THRESHOLD" in env_map
        and env_map["BEYOND_LOW_BATTERY_THRESHOLD"].strip()
    ):
        cfg.low_battery_threshold = int(env_map["BEYOND_LOW_BATTERY_THRESHOLD"])
    if (
        "BEYOND_HIGH_RAM_THRESHOLD" in env_map
        and env_map["BEYOND_HIGH_RAM_THRESHOLD"].strip()
    ):
        cfg.high_ram_threshold = int(env_map["BEYOND_HIGH_RAM_THRESHOLD"])
    if "BEYOND_MEMORY_DB" in env_map and env_map["BEYOND_MEMORY_DB"].strip():
        cfg.memory_db_path = _resolve_path(
            env_map["BEYOND_MEMORY_DB"].strip(), resolved_base
        )
    if "BEYOND_MEMORY_JSON" in env_map and env_map["BEYOND_MEMORY_JSON"].strip():
        cfg.memory_json_path = _resolve_path(
            env_map["BEYOND_MEMORY_JSON"].strip(), resolved_base
        )
    if "BEYOND_KNOWLEDGE_DB" in env_map and env_map["BEYOND_KNOWLEDGE_DB"].strip():
        cfg.knowledge_db_path = _resolve_path(
            env_map["BEYOND_KNOWLEDGE_DB"].strip(), resolved_base
        )

    return cfg
