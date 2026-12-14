"""Runtime plugin loader and policy bridge for Beyond."""

from __future__ import annotations

import functools
import importlib
import importlib.util
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beyond.core.policy import (
    ALLOWED_PLUGIN_PERMISSIONS,
    PolicyDecision,
    TaintSource,
    check_plugin_permissions,
    decide,
)
from beyond.plugins.manifest import PluginManifest, parse_manifest
from beyond.tools.meta import ToolMeta, get_tool_meta

__all__ = [
    "LoadedPlugin",
    "PluginLoadError",
    "collect_plugin_tools",
    "is_plugin_enabled",
    "load_plugin",
    "load_plugins",
    "make_plugin_policy_fn",
]


class PluginLoadError(RuntimeError):
    """Raised when an enabled plugin fails to load or validate."""


@dataclass(frozen=True, slots=True)
class LoadedPlugin:
    """A validated, loaded Beyond plugin and its registered tools."""

    manifest: PluginManifest
    path: Path
    tools: dict[str, Callable[..., Any]]


def is_plugin_enabled(
    manifest: PluginManifest,
    enabled_plugins: Collection[str] | None = None,
) -> bool:
    """Return True only when ``manifest`` is enabled and explicitly allowlisted.

    Discovered plugins are disabled by default unless their ``manifest.name``
    is present in ``enabled_plugins`` and ``manifest.enabled`` is True.
    """
    if not manifest.enabled or enabled_plugins is None:
        return False
    return manifest.name in enabled_plugins


def _resolve_entrypoint_file(plugin_dir: Path, module_name: str) -> Path | None:
    """Resolve a dotted module name to a file inside ``plugin_dir``, if present."""
    parts = module_name.split(".")
    if any(not part or part in {".", ".."} or "/" in part or "\\" in part for part in parts):
        raise PluginLoadError(f"Invalid plugin module name: {module_name!r}")

    base = plugin_dir.resolve()
    py_candidate = (base.joinpath(*parts)).with_suffix(".py")
    pkg_candidate = base.joinpath(*parts, "__init__.py")
    for candidate in (py_candidate, pkg_candidate):
        resolved = candidate.resolve()
        if resolved != base and base not in resolved.parents:
            raise PluginLoadError(f"Plugin module path escapes directory: {module_name!r}")
        if resolved.is_file():
            return resolved
    return None


def _load_entrypoint(plugin_dir: Path, manifest: PluginManifest) -> Callable[..., Any]:
    """Import and return the callable entrypoint declared in ``manifest``."""
    module_name, sep, attr_name = manifest.entrypoint.partition(":")
    module_name = module_name.strip()
    attr_name = attr_name.strip()
    if not sep or not module_name or not attr_name:
        raise PluginLoadError(
            f"Plugin {manifest.name!r} has invalid entrypoint {manifest.entrypoint!r}"
        )

    file_path = _resolve_entrypoint_file(plugin_dir, module_name)
    if file_path is not None:
        unique_name = f"_beyond_plugin_{manifest.name}_{module_name}".replace("-", "_")
        spec = importlib.util.spec_from_file_location(unique_name, file_path)
        if spec is None or spec.loader is None:
            raise PluginLoadError(
                f"Cannot create module spec for plugin {manifest.name!r} at {file_path}"
            )
        module = importlib.util.module_from_spec(spec)
        sys.modules[unique_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            sys.modules.pop(unique_name, None)
            raise PluginLoadError(
                f"Failed to import plugin {manifest.name!r} from {file_path}: {exc}"
            ) from exc
    else:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            raise PluginLoadError(
                f"Failed to import plugin {manifest.name!r} module {module_name!r}: {exc}"
            ) from exc

    target = getattr(module, attr_name, None)
    if target is None or not callable(target):
        raise PluginLoadError(
            f"Plugin {manifest.name!r} entrypoint {manifest.entrypoint!r} is not callable"
        )
    return target


def _extract_tools(raw: Any, plugin_name: str) -> list[Callable[..., Any]]:
    """Normalize entrypoint return value into a list of ``@tool`` callables."""
    if callable(raw):
        candidates = [raw]
    elif isinstance(raw, Mapping):
        candidates = list(raw.values())
    elif isinstance(raw, Iterable) and not isinstance(raw, (str, bytes, bytearray)):
        candidates = list(raw)
    else:
        raise PluginLoadError(
            f"Plugin {plugin_name!r} entrypoint must return a tool or collection of tools"
        )

    for fn in candidates:
        if not callable(fn):
            raise PluginLoadError(
                f"Plugin {plugin_name!r} returned non-callable tool {fn!r}"
            )
        if get_tool_meta(fn) is None:
            raise PluginLoadError(
                f"Plugin {plugin_name!r} tool {getattr(fn, '__name__', fn)!r} "
                "must be decorated with @tool"
            )
    return candidates


def _get_required_permissions(fn: Callable[..., Any], meta: ToolMeta) -> tuple[str, ...]:
    """Determine required manifest permissions for a plugin tool."""
    explicit = getattr(fn, "_required_permissions", None)
    if explicit is not None:
        if isinstance(explicit, str):
            return (explicit.strip(),) if explicit.strip() else ()
        return tuple(str(p).strip() for p in explicit if str(p).strip())
    if meta.group in ALLOWED_PLUGIN_PERMISSIONS:
        return (meta.group,)
    return ()


def _wrap_plugin_tool(
    fn: Callable[..., Any],
    manifest: PluginManifest,
    required_permissions: tuple[str, ...],
) -> Callable[..., Any]:
    """Wrap a plugin tool so direct calls also enforce manifest permissions."""

    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        ok, reason = check_plugin_permissions(required_permissions, manifest.permissions)
        if not ok:
            raise PermissionError(reason)
        return fn(*args, **kwargs)

    setattr(wrapped, "_plugin_manifest", manifest)
    setattr(wrapped, "_required_permissions", required_permissions)
    return wrapped


def load_plugin(
    plugin_dir: Path,
    manifest: PluginManifest | None = None,
) -> LoadedPlugin:
    """Load and validate a single enabled plugin from ``plugin_dir``."""
    resolved_manifest = manifest or parse_manifest(plugin_dir / "manifest.toml")
    if not resolved_manifest.enabled:
        raise PluginLoadError(
            f"Plugin {resolved_manifest.name!r} is disabled in its manifest"
        )

    entrypoint = _load_entrypoint(plugin_dir, resolved_manifest)
    raw_tools = entrypoint()
    tool_fns = _extract_tools(raw_tools, resolved_manifest.name)

    tools: dict[str, Callable[..., Any]] = {}
    for fn in tool_fns:
        meta = get_tool_meta(fn)
        assert meta is not None
        if meta.name in tools:
            raise PluginLoadError(
                f"Plugin {resolved_manifest.name!r} defines duplicate tool {meta.name!r}"
            )
        req_perms = _get_required_permissions(fn, meta)
        tools[meta.name] = _wrap_plugin_tool(fn, resolved_manifest, req_perms)

    return LoadedPlugin(manifest=resolved_manifest, path=plugin_dir, tools=tools)


def load_plugins(
    plugins_dir: Path,
    *,
    enabled_plugins: Collection[str] | None = None,
) -> list[LoadedPlugin]:
    """Discover plugins in ``plugins_dir`` and load only explicitly enabled ones."""
    if not plugins_dir.is_dir():
        return []

    loaded: list[LoadedPlugin] = []
    for entry in sorted(plugins_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        manifest_path = entry / "manifest.toml"
        if not manifest_path.is_file():
            continue
        manifest = parse_manifest(manifest_path)
        if not is_plugin_enabled(manifest, enabled_plugins):
            continue
        loaded.append(load_plugin(entry, manifest=manifest))
    return loaded


def collect_plugin_tools(
    loaded_plugins: Sequence[LoadedPlugin],
) -> dict[str, Callable[..., Any]]:
    """Collect all tools from ``loaded_plugins`` into a single registry mapping."""
    registry: dict[str, Callable[..., Any]] = {}
    for plugin in loaded_plugins:
        for name, fn in plugin.tools.items():
            if name in registry:
                raise PluginLoadError(
                    f"Duplicate plugin tool name {name!r} from plugin {plugin.manifest.name!r}"
                )
            registry[name] = fn
    return registry


def make_plugin_policy_fn(
    loaded_plugins: Sequence[LoadedPlugin],
) -> Callable[..., PolicyDecision]:
    """Build a ``ToolDispatcher`` policy callback that enforces plugin permissions."""
    tool_scopes: dict[str, tuple[PluginManifest, tuple[str, ...]]] = {}
    for plugin in loaded_plugins:
        for name, fn in plugin.tools.items():
            req_perms = tuple(getattr(fn, "_required_permissions", ()))
            tool_scopes[name] = (plugin.manifest, req_perms)

    def policy_fn(
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        meta: ToolMeta | None = None,
        taint: Any = TaintSource.NONE,
        confirmed: bool = False,
    ) -> PolicyDecision:
        tier = meta.tier if meta is not None else -1
        group = meta.group if meta is not None else ""
        scope = tool_scopes.get(tool_name)
        if scope is None:
            return decide(
                tool_name,
                tier=tier,
                group=group,
                args=args,
                taint=taint,
                confirmed=confirmed,
            )
        manifest, req_perms = scope
        return decide(
            tool_name,
            tier=tier,
            group=group,
            args=args,
            taint=taint,
            confirmed=confirmed,
            plugin_permissions=manifest.permissions,
            required_permissions=req_perms,
        )

    return policy_fn
