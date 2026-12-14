"""Unit tests for beyond.plugins.loader and core.policy plugin permission gating."""

from __future__ import annotations

from pathlib import Path

import pytest

from beyond.core.policy import TaintSource, check_plugin_permissions, decide
from beyond.plugins.loader import (
    PluginLoadError,
    collect_plugin_tools,
    is_plugin_enabled,
    load_plugin,
    load_plugins,
    make_plugin_policy_fn,
)
from beyond.plugins.manifest import PluginManifest
from beyond.tools.meta import ToolDispatcher, tool


def _write_plugin(
    base_dir: Path,
    dir_name: str,
    manifest_toml: str,
    module_name: str | None = None,
    module_code: str | None = None,
) -> Path:
    plugin_dir = base_dir / dir_name
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "manifest.toml").write_text(manifest_toml.strip(), encoding="utf-8")
    if module_name and module_code is not None:
        (plugin_dir / f"{module_name}.py").write_text(module_code.strip(), encoding="utf-8")
    return plugin_dir


def test_discovered_plugins_disabled_by_default(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    _write_plugin(
        tmp_path,
        "weather",
        'name = "weather"\nversion = "1.0.0"\npermissions = ["web"]\nentrypoint = "weather_mod:register"',
        "weather_mod",
        (
            f"from pathlib import Path\nfrom beyond.tools.meta import tool\n"
            f"Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n"
            f"@tool(tier=0, group='web')\ndef get_weather(city: str) -> str: return city\n"
            f"def register(): return [get_weather]"
        ),
    )

    loaded = load_plugins(tmp_path)
    assert loaded == []
    assert not marker.exists()


def test_manifest_enabled_false_never_loads_even_if_allowlisted(tmp_path: Path) -> None:
    marker = tmp_path / "disabled_ran.txt"
    plugin_dir = _write_plugin(
        tmp_path,
        "disabled_plugin",
        'name = "disabled_plugin"\nversion = "1.0.0"\npermissions = ["web"]\nentrypoint = "mod:register"\nenabled = false',
        "mod",
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran', encoding='utf-8')\ndef register(): return []",
    )

    assert load_plugins(tmp_path, enabled_plugins={"disabled_plugin"}) == []
    assert not marker.exists()

    with pytest.raises(PluginLoadError, match="disabled"):
        load_plugin(plugin_dir)


def test_load_explicitly_enabled_plugin_and_execute_tool(tmp_path: Path) -> None:
    _write_plugin(
        tmp_path,
        "weather",
        'name = "weather"\nversion = "1.0.0"\npermissions = ["web"]\nentrypoint = "weather_mod:register"',
        "weather_mod",
        (
            "from beyond.tools.meta import tool\n"
            "@tool(tier=0, group='web')\n"
            "def get_weather(city: str) -> str: return f'clear in {city}'\n"
            "def register(): return [get_weather]"
        ),
    )

    loaded = load_plugins(tmp_path, enabled_plugins={"weather"})
    assert len(loaded) == 1
    assert loaded[0].manifest.name == "weather"

    tools = collect_plugin_tools(loaded)
    assert list(tools) == ["get_weather"]
    assert tools["get_weather"](city="Seattle") == "clear in Seattle"


def test_load_plugin_rejects_unannotated_tool(tmp_path: Path) -> None:
    _write_plugin(
        tmp_path,
        "raw_plugin",
        'name = "raw_plugin"\nversion = "0.1.0"\nentrypoint = "raw_mod:register"',
        "raw_mod",
        "def plain_fn() -> str: return 'nope'\ndef register(): return [plain_fn]",
    )

    with pytest.raises(PluginLoadError, match="@tool"):
        load_plugins(tmp_path, enabled_plugins={"raw_plugin"})


def test_load_plugin_rejects_path_traversal_entrypoint(tmp_path: Path) -> None:
    plugin_dir = _write_plugin(
        tmp_path,
        "evil",
        'name = "evil"\nversion = "0.1.0"\nentrypoint = "../escape:register"',
    )

    with pytest.raises(PluginLoadError, match="Invalid plugin module name"):
        load_plugin(plugin_dir)


def test_collect_plugin_tools_rejects_duplicates(tmp_path: Path) -> None:
    for plugin_name in ("one", "two"):
        _write_plugin(
            tmp_path,
            plugin_name,
            f"""
name = "{plugin_name}"
version = "0.1.0"
entrypoint = "mod:register"
""",
            "mod",
            """
from beyond.tools.meta import tool

@tool(tier=0, group="general")
def shared_tool() -> str:
    return "ok"

def register():
    return [shared_tool]
""",
        )

    loaded = load_plugins(tmp_path, enabled_plugins={"one", "two"})
    with pytest.raises(PluginLoadError, match="Duplicate plugin tool name"):
        collect_plugin_tools(loaded)


def test_is_plugin_enabled_logic() -> None:
    enabled_manifest = PluginManifest(
        name="alpha",
        version="1.0.0",
        description="",
        permissions=(),
        entrypoint="alpha:reg",
        enabled=True,
    )
    disabled_manifest = PluginManifest(
        name="alpha",
        version="1.0.0",
        description="",
        permissions=(),
        entrypoint="alpha:reg",
        enabled=False,
    )
    assert is_plugin_enabled(enabled_manifest, None) is False
    assert is_plugin_enabled(enabled_manifest, set()) is False
    assert is_plugin_enabled(enabled_manifest, {"alpha"}) is True
    assert is_plugin_enabled(disabled_manifest, {"alpha"}) is False


def test_policy_denies_undeclared_plugin_permissions() -> None:
    # Declared permission -> allowed
    allowed = decide(
        "fetch_news",
        tier=0,
        group="web",
        plugin_permissions=("web",),
        required_permissions="web",
    )
    assert allowed.allowed is True
    assert allowed.require_confirm is False

    # Undeclared permission -> denied even if tier=0 and confirmed=True
    denied = decide(
        "write_notes",
        tier=0,
        group="files_write",
        confirmed=True,
        plugin_permissions=("web",),
        required_permissions="files_write",
    )
    assert denied.allowed is False
    assert denied.require_confirm is False
    assert "files_write" in denied.reason

    # Group-inferred permission when required_permissions omitted -> denied if undeclared
    inferred_denied = decide(
        "send_mail",
        tier=2,
        group="email",
        confirmed=True,
        plugin_permissions=("web",),
    )
    assert inferred_denied.allowed is False
    assert "email" in inferred_denied.reason

    # Missing plugin_permissions when required_permissions given -> fail closed
    no_perms = decide(
        "fetch_news",
        tier=0,
        group="web",
        plugin_permissions=None,
        required_permissions="web",
    )
    assert no_perms.allowed is False


def test_check_plugin_permissions_validation() -> None:
    assert check_plugin_permissions(None, None) == (True, "")
    assert check_plugin_permissions((), ()) == (True, "")
    assert check_plugin_permissions(("web", "memory"), ("memory", "web")) == (True, "")

    ok, reason = check_plugin_permissions("root_shell", ("web",))
    assert ok is False
    assert "Unknown" in reason

    ok_bad_type, _ = check_plugin_permissions(123, ("web",))  # type: ignore[arg-type]
    assert ok_bad_type is False


def test_dispatcher_enforces_manifest_permissions_on_plugin_tools(tmp_path: Path) -> None:
    _write_plugin(
        tmp_path,
        "mixed",
        """
name = "mixed"
version = "1.0.0"
permissions = ["web"]
entrypoint = "mixed_mod:register"
""",
        "mixed_mod",
        """
from beyond.tools.meta import tool

@tool(tier=0, group="web")
def web_ping() -> str:
    return "pong"

@tool(tier=1, group="files_write")
def secret_write() -> str:
    return "wrote"

def register():
    return [web_ping, secret_write]
""",
    )

    loaded = load_plugins(tmp_path, enabled_plugins={"mixed"})
    tools = collect_plugin_tools(loaded)
    policy_fn = make_plugin_policy_fn(loaded)
    dispatcher = ToolDispatcher(tools=tools, policy_fn=policy_fn)

    ok_res = dispatcher.dispatch("web_ping", taint=TaintSource.NONE)
    assert ok_res.ok is True
    assert ok_res.output == "pong"

    denied_res = dispatcher.dispatch("secret_write", confirmed=True)
    assert denied_res.ok is False
    assert "files_write" in denied_res.output

    with pytest.raises(PermissionError, match="files_write"):
        tools["secret_write"]()
