"""Unit tests for beyond.plugins.manifest."""

from __future__ import annotations

from pathlib import Path

import pytest

from beyond.plugins.manifest import (
    ALLOWED_PERMISSIONS,
    PluginManifest,
    PluginManifestError,
    discover_manifests,
    parse_manifest,
)


def _write_manifest(plugin_dir: Path, content: str) -> Path:
    plugin_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = plugin_dir / "manifest.toml"
    manifest_path.write_text(content, encoding="utf-8")
    return manifest_path


def test_parse_valid_manifest(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path / "weather",
        """
name = "weather"
version = "1.0.0"
description = "Weather lookup plugin"
permissions = ["web", "memory"]
entrypoint = "weather_plugin:register"
enabled = false
""".strip(),
    )

    manifest = parse_manifest(path)
    assert manifest == PluginManifest(
        name="weather",
        version="1.0.0",
        description="Weather lookup plugin",
        permissions=("web", "memory"),
        entrypoint="weather_plugin:register",
        enabled=False,
    )


def test_parse_manifest_defaults(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path / "minimal",
        """
name = "minimal"
version = "0.1.0"
entrypoint = "minimal:init"
""".strip(),
    )

    manifest = parse_manifest(path)
    assert manifest.description == ""
    assert manifest.permissions == ()
    assert manifest.enabled is True


@pytest.mark.parametrize("missing_field", ["name", "version", "entrypoint"])
def test_parse_manifest_missing_required_field(
    tmp_path: Path, missing_field: str
) -> None:
    fields = {
        "name": 'name = "demo"',
        "version": 'version = "0.1.0"',
        "entrypoint": 'entrypoint = "demo:run"',
    }
    del fields[missing_field]
    path = _write_manifest(tmp_path / "broken", "\n".join(fields.values()))

    with pytest.raises(PluginManifestError, match=missing_field):
        parse_manifest(path)


def test_parse_manifest_empty_required_field(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path / "empty_name",
        """
name = "   "
version = "0.1.0"
entrypoint = "demo:run"
""".strip(),
    )

    with pytest.raises(PluginManifestError, match="name"):
        parse_manifest(path)


def test_parse_manifest_unknown_permission(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path / "bad_perm",
        """
name = "bad_perm"
version = "0.1.0"
entrypoint = "bad:run"
permissions = ["web", "root_shell"]
""".strip(),
    )

    with pytest.raises(PluginManifestError, match="root_shell"):
        parse_manifest(path)


def test_parse_manifest_all_allowed_permissions(tmp_path: Path) -> None:
    perms_toml = ", ".join(f'"{p}"' for p in sorted(ALLOWED_PERMISSIONS))
    path = _write_manifest(
        tmp_path / "all_perms",
        f"""
name = "all_perms"
version = "0.1.0"
entrypoint = "all_perms:run"
permissions = [{perms_toml}]
""".strip(),
    )

    manifest = parse_manifest(path)
    assert set(manifest.permissions) == ALLOWED_PERMISSIONS


def test_parse_manifest_invalid_toml(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path / "bad_toml", "name = [unclosed")

    with pytest.raises(PluginManifestError, match="Invalid TOML"):
        parse_manifest(path)


def test_parse_manifest_invalid_types(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path / "bad_types",
        """
name = "bad_types"
version = "0.1.0"
entrypoint = "bad:run"
enabled = "yes"
""".strip(),
    )

    with pytest.raises(PluginManifestError, match="enabled"):
        parse_manifest(path)


def test_discover_manifests_valid(tmp_path: Path) -> None:
    _write_manifest(
        tmp_path / "alpha",
        """
name = "alpha"
version = "1.0.0"
entrypoint = "alpha:register"
permissions = ["comms"]
""".strip(),
    )
    _write_manifest(
        tmp_path / "beta",
        """
name = "beta"
version = "2.0.0"
entrypoint = "beta:register"
permissions = ["calendar", "email"]
""".strip(),
    )
    # Non-plugin directory and stray file should be ignored.
    (tmp_path / "no_manifest_dir").mkdir()
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    manifests = discover_manifests(tmp_path)
    assert [m.name for m in manifests] == ["alpha", "beta"]


def test_discover_manifests_missing_dir(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    assert discover_manifests(missing_dir) == []
