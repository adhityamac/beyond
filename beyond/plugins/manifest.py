"""Plugin manifest parser and discovery for Beyond."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ALLOWED_PERMISSIONS",
    "PluginManifest",
    "PluginManifestError",
    "discover_manifests",
    "parse_manifest",
]

ALLOWED_PERMISSIONS = frozenset(
    {
        "web",
        "files_read",
        "files_write",
        "memory",
        "apps",
        "comms",
        "calendar",
        "email",
    }
)


class PluginManifestError(ValueError):
    """Raised when a plugin manifest is missing, malformed, or invalid."""


@dataclass(frozen=True, slots=True)
class PluginManifest:
    """Validated metadata for a Beyond plugin."""

    name: str
    version: str
    description: str
    permissions: tuple[str, ...]
    entrypoint: str
    enabled: bool = True


def _require_non_empty_str(data: dict[str, Any], key: str, path: Path) -> str:
    """Return a required non-empty string field or raise PluginManifestError."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PluginManifestError(
            f"Manifest {path} missing or invalid required field {key!r}"
        )
    return value.strip()


def _parse_permissions(raw: Any, path: Path) -> tuple[str, ...]:
    """Validate and normalize the manifest permissions list."""
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise PluginManifestError(
            f"Manifest {path} field 'permissions' must be a list of strings"
        )
    unknown = sorted({perm for perm in raw if perm not in ALLOWED_PERMISSIONS})
    if unknown:
        raise PluginManifestError(
            f"Manifest {path} has unknown permissions: {', '.join(unknown)}"
        )
    return tuple(raw)


def parse_manifest(path: Path) -> PluginManifest:
    """Parse and validate a plugin ``manifest.toml`` file."""
    try:
        with path.open("rb") as handle:
            raw_data = tomllib.load(handle)
    except OSError as exc:
        raise PluginManifestError(f"Cannot read manifest {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise PluginManifestError(f"Invalid TOML in {path}: {exc}") from exc

    data: dict[str, Any] = raw_data
    if "name" not in data and isinstance(data.get("plugin"), dict):
        data = data["plugin"]

    name = _require_non_empty_str(data, "name", path)
    version = _require_non_empty_str(data, "version", path)
    entrypoint = _require_non_empty_str(data, "entrypoint", path)

    description = data.get("description", "")
    if not isinstance(description, str):
        raise PluginManifestError(
            f"Manifest {path} field 'description' must be a string"
        )

    enabled = data.get("enabled", True)
    if not isinstance(enabled, bool):
        raise PluginManifestError(
            f"Manifest {path} field 'enabled' must be a boolean"
        )

    permissions = _parse_permissions(data.get("permissions"), path)

    return PluginManifest(
        name=name,
        version=version,
        description=description,
        permissions=permissions,
        entrypoint=entrypoint,
        enabled=enabled,
    )


def discover_manifests(plugins_dir: Path) -> list[PluginManifest]:
    """Discover and validate all ``plugins/<name>/manifest.toml`` files."""
    if not plugins_dir.is_dir():
        return []

    manifests: list[PluginManifest] = []
    for entry in sorted(plugins_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        manifest_path = entry / "manifest.toml"
        if not manifest_path.is_file():
            continue
        manifests.append(parse_manifest(manifest_path))
    return manifests
