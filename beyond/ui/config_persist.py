"""Clean, atomic TOML persistence helpers for Beyond config and plugin manifests."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path
import re
import tomllib
from typing import Any

from beyond.plugins.manifest import PluginManifest, PluginManifestError, parse_manifest
from beyond.safety.undo import atomic_write_text

_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")

__all__ = [
    "discover_plugins",
    "dumps_toml",
    "load_raw_toml",
    "save_config_updates",
    "set_plugin_enabled",
]


def _fmt_key(key: str) -> str:
    return key if _BARE_KEY_RE.fullmatch(key) else json.dumps(key)


def _fmt_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float cannot be serialized to TOML: {value!r}")
        return repr(value)
    if isinstance(value, Path):
        return json.dumps(value.as_posix())
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt_value(item) for item in value if item is not None) + "]"
    if isinstance(value, Mapping):
        inner = ", ".join(f"{_fmt_key(str(k))} = {_fmt_value(v)}" for k, v in value.items() if v is not None)
        return "{ " + inner + " }"
    return json.dumps(str(value))


def _emit_table(lines: list[str], data: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> None:
    scalars = [(k, v) for k, v in data.items() if v is not None and not isinstance(v, Mapping)]
    tables = [(k, v) for k, v in data.items() if isinstance(v, Mapping)]

    if prefix and (scalars or not tables):
        lines.append(f"[{'.'.join(_fmt_key(str(p)) for p in prefix)}]")
    for key, val in scalars:
        lines.append(f"{_fmt_key(str(key))} = {_fmt_value(val)}")
    if prefix and scalars and tables:
        lines.append("")

    for idx, (key, sub) in enumerate(tables):
        if not prefix and (scalars or idx > 0):
            lines.append("")
        _emit_table(lines, sub, (*prefix, str(key)))


def dumps_toml(data: Mapping[str, Any]) -> str:
    """Serialize ``data`` into valid TOML with top-level keys before tables."""
    lines: list[str] = []
    _emit_table(lines, data)
    text = "\n".join(lines).rstrip() + "\n"
    tomllib.loads(text)
    return text


def load_raw_toml(path: Path | None) -> dict[str, Any]:
    """Read a TOML file into a dict, returning ``{}`` if missing."""
    if path is None or not Path(path).is_file():
        return {}
    with Path(path).open("rb") as fh:
        return tomllib.load(fh)


def save_config_updates(
    config_path: Path,
    updates: Mapping[str, Any],
    *,
    mcp_toggles: Mapping[str, bool] | None = None,
    backup_dir: Path | None = None,
) -> Path:
    """Merge ``updates`` and ``mcp_toggles`` into ``config_path`` atomically."""
    target = Path(config_path)
    data = load_raw_toml(target)
    for key, val in updates.items():
        if val is not None:
            data[str(key)] = val
    if mcp_toggles:
        servers = data.get("mcp_servers")
        if not isinstance(servers, dict):
            servers = {}
            data["mcp_servers"] = servers
        for name, enabled in mcp_toggles.items():
            entry = servers.get(name)
            if not isinstance(entry, dict):
                entry = {}
                servers[name] = entry
            entry["enabled"] = bool(enabled)
    serialized = dumps_toml(data)
    return atomic_write_text(target, serialized, backup_dir=backup_dir)


def discover_plugins(plugins_dir: Path | None) -> list[tuple[Path, PluginManifest]]:
    """Return ``(manifest_path, PluginManifest)`` pairs found under ``plugins_dir``."""
    if plugins_dir is None or not Path(plugins_dir).is_dir():
        return []
    found: list[tuple[Path, PluginManifest]] = []
    for entry in sorted(Path(plugins_dir).iterdir(), key=lambda p: p.name):
        manifest_path = entry / "manifest.toml"
        if not entry.is_dir() or not manifest_path.is_file():
            continue
        try:
            found.append((manifest_path, parse_manifest(manifest_path)))
        except PluginManifestError:
            continue
    return found


def set_plugin_enabled(
    manifest_path: Path,
    enabled: bool,
    *,
    backup_dir: Path | None = None,
) -> Path:
    """Update ``enabled`` in a plugin ``manifest.toml`` atomically."""
    target = Path(manifest_path)
    data = load_raw_toml(target)
    if "name" not in data and isinstance(data.get("plugin"), dict):
        data["plugin"]["enabled"] = bool(enabled)
    else:
        data["enabled"] = bool(enabled)
    serialized = dumps_toml(data)
    return atomic_write_text(target, serialized, backup_dir=backup_dir)
