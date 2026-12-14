"""Configuration loading and defaults for Beyond."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["DEFAULT_APPS", "DEFAULT_SEARCH_DIRS", "BeyondConfig", "load_config"]

DEFAULT_APPS: dict[str, str] = {
    "notepad": "notepad", "calculator": "calc", "paint": "mspaint",
    "file explorer": "explorer", "chrome": "chrome", "edge": "msedge",
    "vscode": "code", "spotify": "spotify",
}
DEFAULT_SEARCH_DIRS: tuple[str, ...] = ("Desktop", "Documents", "Downloads")

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})
_VALID_TTS_ENGINES = frozenset({"auto", "local", "edge", "sapi"})
_VALID_VRAM_PROFILES = frozenset({"standard", "high-vram"})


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
    if isinstance(value, str) and (not value.strip() or value.strip().lower() == "none"):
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
    return None if (not raw or raw.lower() == "none") else _resolve_path(raw, base_dir)


def _parse_choice(value: Any, *, key: str, valid: frozenset[str]) -> str:
    norm = str(value).strip().lower()
    if norm not in valid:
        raise ValueError(f"Invalid {key}: {value!r} (expected one of: {', '.join(sorted(valid))})")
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
    heavy_model: str = ""
    vram_profile: str = "standard"
    embed_model: str = "qwen3-embedding:0.6b"
    num_ctx: int = 32768
    keep_alive: str = "20m"
    max_history: int = 20
    max_tool_rounds: int = 10
    hotkey: str = "f9"
    wake_enabled: bool = True
    wake_word: str = "beyond"
    barge_in_enabled: bool = True
    aec_enabled: bool = True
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
    allowed_search_dirs: tuple[Path, ...] = field(default_factory=lambda: _resolve_search_dirs(DEFAULT_SEARCH_DIRS))
    knowledge_dirs: tuple[Path, ...] = field(default_factory=lambda: _resolve_search_dirs(DEFAULT_SEARCH_DIRS))
    apps: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_APPS))
    routines: dict[str, dict[str, Any]] = field(default_factory=dict)
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    base_dir: Path = field(default_factory=_default_base_dir)
    memory_json_path: Path = field(default_factory=lambda: _default_base_dir() / "memory.json")
    memory_db_path: Path = field(default_factory=lambda: _default_base_dir() / "memory.db")
    knowledge_db_path: Path = field(default_factory=lambda: _default_base_dir() / "beyond_knowledge.db")


def _parse_scalar(kind: str, val: Any, key: str, base: Path) -> Any:
    if kind == "str":
        return str(val)
    if kind == "str_strip":
        return str(val).strip()
    if kind == "int":
        return int(val)
    if kind == "float":
        return float(val)
    if kind == "pos_int":
        return _parse_positive_int(val, key=key)
    if kind == "bool":
        return _parse_bool(val, key=key)
    if kind == "rms":
        return _parse_speech_rms(val)
    if kind == "opt_path":
        return _parse_optional_path(val, base)
    if kind == "req_path":
        return _resolve_path(str(val).strip(), base)
    if kind == "tts":
        return _parse_choice(val, key=key, valid=_VALID_TTS_ENGINES)
    if kind == "vram":
        return _parse_choice(val, key=key, valid=_VALID_VRAM_PROFILES)
    if kind == "vad_thresh":
        return _parse_vad_threshold(val, key=key)
    raise ValueError(f"Unknown parser kind: {kind}")


# (toml_key, env_key, config_attr, toml_kind, env_kind)
_SCALAR_FIELDS: tuple[tuple[str, str, str, str, str], ...] = (
    ("name", "BEYOND_NAME", "name", "str", "str_strip"),
    ("heavy_model", "BEYOND_HEAVY_MODEL", "heavy_model", "str_strip", "str_strip"),
    ("vram_profile", "BEYOND_VRAM_PROFILE", "vram_profile", "vram", "vram"),
    ("embed_model", "BEYOND_EMBED_MODEL", "embed_model", "str", "str_strip"),
    ("num_ctx", "BEYOND_NUM_CTX", "num_ctx", "int", "int"),
    ("keep_alive", "BEYOND_KEEP_ALIVE", "keep_alive", "str", "str_strip"),
    ("max_history", "BEYOND_MAX_HISTORY", "max_history", "int", "int"),
    ("max_tool_rounds", "BEYOND_MAX_TOOL_ROUNDS", "max_tool_rounds", "pos_int", "pos_int"),
    ("hotkey", "BEYOND_HOTKEY", "hotkey", "str", "str_strip"),
    ("wake_enabled", "BEYOND_WAKE_ENABLED", "wake_enabled", "bool", "bool"),
    ("wake_word", "BEYOND_WAKE_WORD", "wake_word", "str", "str_strip"),
    ("barge_in_enabled", "BEYOND_BARGE_IN_ENABLED", "barge_in_enabled", "bool", "bool"),
    ("aec_enabled", "BEYOND_AEC_ENABLED", "aec_enabled", "bool", "bool"),
    ("pill_enabled", "BEYOND_PILL_ENABLED", "pill_enabled", "bool", "bool"),
    ("tray_enabled", "BEYOND_TRAY_ENABLED", "tray_enabled", "bool", "bool"),
    ("voice", "BEYOND_VOICE", "voice", "str", "str_strip"),
    ("tts_rate", "BEYOND_TTS_RATE", "tts_rate", "str", "str_strip"),
    ("tts_engine", "BEYOND_TTS_ENGINE", "tts_engine", "tts", "tts"),
    ("local_tts_model", "BEYOND_LOCAL_TTS_MODEL", "local_tts_model", "opt_path", "opt_path"),
    ("local_tts_voices", "BEYOND_LOCAL_TTS_VOICES", "local_tts_voices", "opt_path", "opt_path"),
    ("stt_size", "BEYOND_STT_SIZE", "stt_size", "str", "str_strip"),
    ("sample_rate", "BEYOND_SAMPLE_RATE", "sample_rate", "int", "int"),
    ("speech_rms", "BEYOND_SPEECH_RMS", "speech_rms", "rms", "rms"),
    ("vad_model_path", "BEYOND_VAD_MODEL", "vad_model_path", "opt_path", "opt_path"),
    ("vad_threshold", "BEYOND_VAD_THRESHOLD", "vad_threshold", "vad_thresh", "vad_thresh"),
    ("top_k_memories", "BEYOND_TOP_K_MEMORIES", "top_k_memories", "int", "int"),
    ("memory_dedup_threshold", "BEYOND_MEMORY_DEDUP_THRESHOLD", "memory_dedup_threshold", "float", "float"),
    ("low_battery_threshold", "BEYOND_LOW_BATTERY_THRESHOLD", "low_battery_threshold", "int", "int"),
    ("high_ram_threshold", "BEYOND_HIGH_RAM_THRESHOLD", "high_ram_threshold", "int", "int"),
    ("memory_db", "BEYOND_MEMORY_DB", "memory_db_path", "req_path", "req_path"),
    ("memory_json", "BEYOND_MEMORY_JSON", "memory_json_path", "req_path", "req_path"),
    ("knowledge_db", "BEYOND_KNOWLEDGE_DB", "knowledge_db_path", "req_path", "req_path"),
)

_KNOWN_TOP_LEVEL_KEYS = frozenset(
    {k for k, *_ in _SCALAR_FIELDS}
    | {"model", "briefing_times", "allowed_search_dirs", "knowledge_dirs", "apps", "routines", "mcp_servers"}
)


def _parse_table_section(
    raw: Any, section: str, *, normalize_key: Callable[[str], str], nested_tables: bool = True
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"[{section}] in config.toml must be a table")
    parsed: dict[str, Any] = {}
    for k, v in raw.items():
        if nested_tables and not isinstance(v, Mapping):
            raise ValueError(f"[{section}.{k}] in config.toml must be a table")
        if norm := normalize_key(str(k)):
            parsed[norm] = dict(v) if nested_tables else str(v)
    return parsed


def _load_toml(config_path: Path | None, resolved_base: Path) -> dict[str, Any]:
    if config_path is not None:
        cfg_file = _resolve_path(config_path, resolved_base)
        if not cfg_file.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_file}")
        with cfg_file.open("rb") as fh:
            return tomllib.load(fh)
    default_toml = resolved_base / "config.toml"
    if default_toml.exists():
        with default_toml.open("rb") as fh:
            return tomllib.load(fh)
    return {}


def load_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> BeyondConfig:
    """Load configuration from defaults, optional TOML file, and BEYOND_* env vars."""
    resolved_base = Path(base_dir).resolve() if base_dir is not None else _default_base_dir()
    env_map = os.environ if env is None else env
    toml_data = _load_toml(config_path, resolved_base)

    unknown_keys = sorted(set(toml_data.keys()) - _KNOWN_TOP_LEVEL_KEYS)
    if unknown_keys:
        raise ValueError(f"Unknown configuration key(s) in config.toml: {', '.join(unknown_keys)}")

    cfg = BeyondConfig(
        base_dir=resolved_base,
        memory_json_path=resolved_base / "memory.json",
        memory_db_path=resolved_base / "memory.db",
        knowledge_db_path=resolved_base / "beyond_knowledge.db",
    )

    if "model" in toml_data and str(toml_data["model"]).strip():
        cfg.model = str(toml_data["model"]).strip()
        cfg.model_explicit = True
    for toml_key, _env_key, attr, toml_kind, _env_kind in _SCALAR_FIELDS:
        if toml_key in toml_data:
            setattr(cfg, attr, _parse_scalar(toml_kind, toml_data[toml_key], toml_key, resolved_base))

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

    if (raw_apps := toml_data.get("apps")) is not None:
        cfg.apps = {**DEFAULT_APPS, **_parse_table_section(raw_apps, "apps", normalize_key=lambda s: s.lower().strip(), nested_tables=False)}
    if (raw_routines := toml_data.get("routines")) is not None:
        cfg.routines = _parse_table_section(raw_routines, "routines", normalize_key=lambda s: s.lower().strip())
    if (raw_mcp := toml_data.get("mcp_servers")) is not None:
        cfg.mcp_servers = _parse_table_section(raw_mcp, "mcp_servers", normalize_key=str.strip)

    if "BEYOND_MODEL" in env_map and env_map["BEYOND_MODEL"].strip():
        cfg.model = env_map["BEYOND_MODEL"].strip()
        cfg.model_explicit = True
    for _toml_key, env_key, attr, _toml_kind, env_kind in _SCALAR_FIELDS:
        if env_key in env_map and env_map[env_key].strip():
            setattr(cfg, attr, _parse_scalar(env_kind, env_map[env_key], env_key, resolved_base))

    return cfg
