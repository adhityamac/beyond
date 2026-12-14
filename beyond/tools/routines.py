"""Declarative routine tools executed strictly via whitelisted actions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from beyond.tools.meta import tool

_WHITELISTED_STEPS = frozenset(
    {"open_apps", "volume", "media", "brightness", "snap", "timer", "say"}
)


def _normalize_routines(
    routines: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Return a lowercase-keyed shallow copy of valid routine definitions."""
    normalized: dict[str, dict[str, Any]] = {}
    for raw_name, spec in routines.items():
        key = str(raw_name).strip().lower()
        if key and isinstance(spec, Mapping):
            normalized[key] = dict(spec)
    return normalized


def _call_action(
    actions: Mapping[str, Callable[..., Any]],
    action_name: str,
    *args: Any,
    **kwargs: Any,
) -> str:
    """Invoke a whitelisted action by name or return a clear unavailable message."""
    fn = actions.get(action_name)
    if fn is None:
        return f"Action '{action_name}' is not available."
    result = fn(*args, **kwargs)
    return str(result) if result is not None else f"{action_name} completed."


def _run_open_apps(value: Any, actions: Mapping[str, Callable[..., Any]]) -> list[str]:
    if isinstance(value, str):
        apps = [value]
    elif isinstance(value, Sequence):
        apps = [str(item) for item in value]
    else:
        return ["open_apps: expected a list of app names."]

    results: list[str] = []
    for app in apps:
        cleaned = app.strip()
        if cleaned:
            results.append(_call_action(actions, "open_app", cleaned))
    return results or ["open_apps: no apps specified."]


def _run_volume(value: Any, actions: Mapping[str, Callable[..., Any]]) -> list[str]:
    if isinstance(value, bool):
        return ["volume: invalid boolean value."]
    if isinstance(value, int):
        return [_call_action(actions, "volume_control", "set", value)]
    if isinstance(value, str):
        return [_call_action(actions, "volume_control", value.strip())]
    if isinstance(value, Mapping):
        act = str(value.get("action", "set")).strip()
        level = value.get("level")
        if level is not None:
            return [_call_action(actions, "volume_control", act, int(level))]
        return [_call_action(actions, "volume_control", act)]
    return ["volume: expected an integer level, action string, or mapping."]


def _run_media(value: Any, actions: Mapping[str, Callable[..., Any]]) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return ["media: expected a media action string."]
    return [_call_action(actions, "media_control", value.strip())]


def _run_brightness(value: Any, actions: Mapping[str, Callable[..., Any]]) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, int):
        return ["brightness: expected an integer percentage (0-100)."]
    return [_call_action(actions, "brightness_control", value)]


def _run_snap(value: Any, actions: Mapping[str, Callable[..., Any]]) -> list[str]:
    pairs: list[tuple[str, str]] = []
    if isinstance(value, Mapping):
        for query, pos in value.items():
            pairs.append((str(query), str(pos)))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            if isinstance(item, Mapping):
                pairs.append((str(item.get("query", "")), str(item.get("position", ""))))
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2:
                pairs.append((str(item[0]), str(item[1])))
            else:
                return ["snap: invalid snap item format."]
    else:
        return ["snap: expected a mapping of {window: position} or list of specs."]

    results: list[str] = []
    for query, pos in pairs:
        results.append(_call_action(actions, "snap_window", query, pos))
    return results or ["snap: no windows specified."]


def _run_timer(value: Any, actions: Mapping[str, Callable[..., Any]]) -> list[str]:
    specs = (
        list(value)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes))
        else [value]
    )
    results: list[str] = []
    for spec in specs:
        if isinstance(spec, str):
            results.append(_call_action(actions, "set_timer", spec.strip()))
        elif isinstance(spec, Mapping):
            duration = str(spec.get("duration", "")).strip()
            label = str(spec.get("label", "timer")).strip() or "timer"
            results.append(_call_action(actions, "set_timer", duration, label))
        else:
            results.append("timer: expected a duration string or {duration, label} mapping.")
    return results


def _run_say(value: Any, say_fn: Callable[[str], Any] | None) -> list[str]:
    text = str(value).strip() if value is not None else ""
    if not text:
        return ["say: empty message."]
    if say_fn is not None:
        say_fn(text)
    return [f"Said: {text}"]


def make_routine_tools(
    routines: Mapping[str, Mapping[str, Any]],
    actions: Mapping[str, Callable[..., Any]],
    say_fn: Callable[[str], Any] | None = None,
) -> tuple[Callable[[], str], Callable[[str], str]]:
    """Create declarative routine tools backed strictly by whitelisted actions.

    Args:
        routines: Mapping of routine names to declarative step dictionaries.
        actions: Whitelisted tool callables (e.g. ``open_app``, ``volume_control``).
        say_fn: Optional callback used for ``say`` steps.

    Returns:
        Tuple of ``(list_routines, run_routine)``.
    """
    routine_map = _normalize_routines(routines)

    @tool(tier=1, group="routines", timeout=30.0)
    def list_routines() -> str:
        """List all configured declarative routines."""
        if not routine_map:
            return "No routines are configured."
        parts: list[str] = []
        for name, spec in routine_map.items():
            desc = str(spec.get("description", "")).strip()
            if desc:
                parts.append(f"{name} ({desc})")
            else:
                steps = [k for k in spec if k in _WHITELISTED_STEPS]
                parts.append(f"{name} [{', '.join(steps) or 'empty'}]")
        return "Configured routines: " + "; ".join(parts) + "."

    @tool(tier=1, group="routines", timeout=30.0)
    def run_routine(name: str) -> str:
        """Run a configured declarative routine by name.

        Args:
            name: Routine name to execute (case-insensitive).
        """
        key = (name or "").strip().lower()
        if not key:
            known = ", ".join(routine_map) or "none"
            return f"Please specify a routine name. Available routines: {known}."

        spec = routine_map.get(key)
        if spec is None:
            known = ", ".join(routine_map) or "none"
            return f"Unknown routine '{name}'. Available routines: {known}."

        outputs: list[str] = []
        for step_key, step_val in spec.items():
            if step_key == "description":
                continue
            if step_key not in _WHITELISTED_STEPS:
                outputs.append(f"Ignored unsupported step '{step_key}'.")
                continue

            try:
                if step_key == "open_apps":
                    outputs.extend(_run_open_apps(step_val, actions))
                elif step_key == "volume":
                    outputs.extend(_run_volume(step_val, actions))
                elif step_key == "media":
                    outputs.extend(_run_media(step_val, actions))
                elif step_key == "brightness":
                    outputs.extend(_run_brightness(step_val, actions))
                elif step_key == "snap":
                    outputs.extend(_run_snap(step_val, actions))
                elif step_key == "timer":
                    outputs.extend(_run_timer(step_val, actions))
                elif step_key == "say":
                    outputs.extend(_run_say(step_val, say_fn))
            except Exception as exc:
                outputs.append(f"Error in {step_key}: {exc}")

        if not outputs:
            return f"Routine '{key}' has no executable steps."
        return f"Routine '{key}' completed: " + " | ".join(outputs)

    return list_routines, run_routine
