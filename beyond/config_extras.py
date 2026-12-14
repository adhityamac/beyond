"""Extended configuration parsers and TOML/env fields for Beyond."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "EXTRA_KNOWN_KEYS",
    "EXTRA_SCALAR_FIELDS",
    "apply_extra_config",
    "parse_bool",
    "parse_scalar",
    "resolve_path",
]

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})
_VALID_TTS_ENGINES = frozenset({"auto", "local", "edge", "sapi"})
_VALID_VRAM_PROFILES = frozenset({"standard", "high-vram"})


def parse_bool(value: Any, *, key: str) -> bool:
    """Parse a boolean from TOML or env string."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _TRUE_STRINGS:
            return True
        if norm in _FALSE_STRINGS:
            return False
    raise ValueError(f"Invalid boolean value for {key}: {value!r}")


def parse_positive_int(value: Any, *, key: str) -> int:
    num = int(value)
    if num < 1:
        raise ValueError(f"{key} must be a positive integer, got {value!r}")
    return num


def parse_speech_rms(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and (not value.strip() or value.strip().lower() == "none"):
        return None
    num = float(value)
    return num if num > 0.0 else None


def resolve_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else base_dir / p


def parse_optional_path(value: Any, base_dir: Path) -> Path | None:
    if value is None:
        return None
    raw = str(value).strip()
    return None if (not raw or raw.lower() == "none") else resolve_path(raw, base_dir)


def parse_choice(value: Any, *, key: str, valid: frozenset[str]) -> str:
    norm = str(value).strip().lower()
    if norm not in valid:
        raise ValueError(f"Invalid {key}: {value!r} (expected one of: {', '.join(sorted(valid))})")
    return norm


def parse_unit_float(value: Any, *, key: str) -> float:
    num = float(value)
    if not 0.0 <= num <= 1.0:
        raise ValueError(f"{key} must be between 0.0 and 1.0, got {value!r}")
    return num


def parse_scalar(kind: str, val: Any, key: str, base: Path) -> Any:
    """Parse a typed scalar configuration value."""
    if kind == "str":
        return str(val)
    if kind == "str_strip":
        return str(val).strip()
    if kind == "int":
        return int(val)
    if kind == "float":
        return float(val)
    if kind == "pos_int":
        return parse_positive_int(val, key=key)
    if kind == "bool":
        return parse_bool(val, key=key)
    if kind == "rms":
        return parse_speech_rms(val)
    if kind == "opt_path":
        return parse_optional_path(val, base)
    if kind == "req_path":
        return resolve_path(str(val).strip(), base)
    if kind == "tts":
        return parse_choice(val, key=key, valid=_VALID_TTS_ENGINES)
    if kind == "vram":
        return parse_choice(val, key=key, valid=_VALID_VRAM_PROFILES)
    if kind == "vad_thresh":
        return parse_unit_float(val, key=key)
    raise ValueError(f"Unknown parser kind: {kind}")


EXTRA_SCALAR_FIELDS: tuple[tuple[str, str, str, str, str], ...] = (
    ("cloud_url", "BEYOND_CLOUD_URL", "cloud_url", "str_strip", "str_strip"),
    ("cloud_model", "BEYOND_CLOUD_MODEL", "cloud_model", "str_strip", "str_strip"),
    ("cloud_api_key", "BEYOND_CLOUD_API_KEY", "cloud_api_key", "str_strip", "str_strip"),
    ("browser_enabled", "BEYOND_BROWSER_ENABLED", "browser_enabled", "bool", "bool"),
    ("connectors_enabled", "BEYOND_CONNECTORS_ENABLED", "connectors_enabled", "bool", "bool"),
    ("server_enabled", "BEYOND_SERVER_ENABLED", "server_enabled", "bool", "bool"),
    ("server_port", "BEYOND_SERVER_PORT", "server_port", "pos_int", "pos_int"),
    ("telegram_enabled", "BEYOND_TELEGRAM_ENABLED", "telegram_enabled", "bool", "bool"),
    ("telegram_token", "BEYOND_TELEGRAM_TOKEN", "telegram_token", "str_strip", "str_strip"),
    ("telegram_chat_id", "BEYOND_TELEGRAM_CHAT_ID", "telegram_chat_id", "str_strip", "str_strip"),
    ("voice_fx", "BEYOND_VOICE_FX", "voice_fx", "vad_thresh", "vad_thresh"),
)

EXTRA_KNOWN_KEYS = frozenset(k for k, *_ in EXTRA_SCALAR_FIELDS)


def apply_extra_config(
    cfg: Any,
    toml_data: Mapping[str, Any],
    env_map: Mapping[str, str],
    base_dir: Path,
) -> None:
    """Apply extended TOML and BEYOND_* scalar fields onto ``cfg``."""
    for toml_key, _env_key, attr, toml_kind, _env_kind in EXTRA_SCALAR_FIELDS:
        if toml_key in toml_data:
            setattr(cfg, attr, parse_scalar(toml_kind, toml_data[toml_key], toml_key, base_dir))
    for _toml_key, env_key, attr, _toml_kind, env_kind in EXTRA_SCALAR_FIELDS:
        if env_key in env_map and env_map[env_key].strip():
            setattr(cfg, attr, parse_scalar(env_kind, env_map[env_key], env_key, base_dir))
