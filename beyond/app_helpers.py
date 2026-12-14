"""CLI parsing and UI/lifecycle helpers for :mod:`beyond.app`."""

from __future__ import annotations

import argparse
import inspect
import queue
import threading
from pathlib import Path
from typing import Any

from beyond.core.events import EventBus, StateChanged
from beyond.core.state import InvalidStateTransition, VoiceState, VoiceStateMachine


def compatible_kwargs(target: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments to those accepted by ``target`` unless it takes ``**kwargs``."""
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters.values()
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return kwargs
    accepted = {p.name for p in params}
    return {k: v for k, v in kwargs.items() if k in accepted}


def build_state_dispatcher(bus: EventBus, pill: Any, logger: Any) -> Any:
    """Create an ``on_state`` callback backed by ``EventBus`` and ``VoiceStateMachine``."""
    machine = VoiceStateMachine(bus=bus)
    current = machine.state.value

    def _on_state_changed(event: StateChanged) -> None:
        if logger is not None:
            logger.info("state_changed %s -> %s", event.previous, event.current)
        if pill is not None:
            pill.set_state(event.current.lower())

    bus.subscribe(StateChanged, _on_state_changed)

    def _dispatch(state_name: str) -> None:
        nonlocal current
        normalized = str(state_name).strip().upper()
        if not normalized or normalized == current:
            return
        try:
            target = VoiceState(normalized)
            machine.transition(target)
            current = machine.state.value
        except (InvalidStateTransition, ValueError):
            prev = current
            current = normalized
            bus.publish(StateChanged(previous=prev, current=normalized))

    return _dispatch


def summarize_history(history: list[dict[str, Any]], max_chars: int = 1000) -> str:
    """Build a concise single-string summary of conversation turns."""
    parts: list[str] = []
    for msg in history:
        role = str(msg.get("role", "")).strip()
        content = str(msg.get("content", "")).strip()
        if not content or role not in {"user", "assistant"}:
            continue
        snippet = " ".join(content.split())
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        parts.append(f"{role}: {snippet}")
    joined = " | ".join(parts)
    if len(joined) > max_chars:
        return joined[: max_chars - 3] + "..."
    return joined


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the Beyond assistant."""
    parser = argparse.ArgumentParser(
        prog="beyond",
        description="Beyond — local English voice assistant for Windows.",
    )
    parser.add_argument("--text", action="store_true", help="Run in text mode (type instead of speaking).")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.toml.")
    parser.add_argument("--no-wake", action="store_true", help="Disable wake-word detection in voice mode.")
    parser.add_argument("--no-pill", action="store_true", help="Disable the floating status pill overlay.")
    parser.add_argument("--no-tray", action="store_true", help="Disable the system tray icon.")
    parser.add_argument("--list-devices", action="store_true", help="Print available audio input/output devices and exit.")
    parser.add_argument("--doctor", action="store_true", help="Run self-diagnostics and exit.")
    parser.add_argument("--quick", action="store_true", help="Skip slow network/model checks during --doctor.")
    parser.add_argument("--install-startup", action="store_true", help="Install Beyond into the Windows Startup folder and exit.")
    parser.add_argument("--remove-startup", action="store_true", help="Remove Beyond from the Windows Startup folder and exit.")
    return parser.parse_args(argv)


def start_pill_or_hud(
    *,
    config: Any,
    args: argparse.Namespace,
    speaker: Any,
    turn_queue: queue.Queue[tuple[str, str]],
    beyond_hud_cls: Any,
    status_pill_cls: Any,
    default_status_pill: Any,
) -> tuple[Any, bool]:
    """Start either the Qt HUD or fallback StatusPill if enabled."""
    if not getattr(config, "pill_enabled", True) or args.text or args.no_pill:
        return None, False
    if beyond_hud_cls is not None and status_pill_cls is default_status_pill:
        def _on_hud_text(text: str) -> None:
            if speaker is not None:
                speaker.interrupt()
            turn_queue.put(("text", text))

        def _on_hud_confirm(approved: bool) -> None:
            if speaker is not None:
                speaker.interrupt()
            turn_queue.put(("text", "yes" if approved else "no"))

        pill = beyond_hud_cls(
            on_interrupt=speaker.interrupt,
            on_stop=speaker.interrupt,
            on_text=_on_hud_text,
            on_confirm=_on_hud_confirm,
            enabled=True,
            title=config.name,
        )
        pill.start()
        return pill, getattr(pill, "_widget", None) is not None
    if status_pill_cls is not None:
        pill_kwargs = compatible_kwargs(
            status_pill_cls,
            {"on_interrupt": speaker.interrupt, "on_stop": speaker.interrupt, "enabled": True, "title": config.name},
        )
        pill = status_pill_cls(**pill_kwargs)
        pill.start()
        return pill, False
    return None, False


def start_tray(
    *,
    tray_cls: Any,
    config: Any,
    pill: Any,
    proactive_engine: Any,
    speech_input: Any,
    speaker: Any,
    stop_requested: threading.Event,
) -> Any:
    """Create and start the system tray controller."""
    pill_visible = pill is not None

    def _toggle_pill() -> None:
        nonlocal pill_visible
        if pill is None:
            return
        pill_visible = not pill_visible
        pill.set_visible(pill_visible)

    def _toggle_dnd() -> None:
        if proactive_engine is not None:
            proactive_engine.set_dnd(not proactive_engine.dnd)

    def _toggle_wake() -> None:
        if speech_input is not None:
            next_wake = not bool(getattr(speech_input, "wake_enabled", True))
            speech_input.wake_enabled = next_wake
            config.wake_enabled = next_wake
        else:
            config.wake_enabled = not bool(getattr(config, "wake_enabled", True))

    def _quit_from_tray() -> None:
        stop_requested.set()
        if speaker is not None:
            speaker.interrupt()

    tray = tray_cls(
        **compatible_kwargs(
            tray_cls,
            {
                "enabled": True,
                "on_toggle_pill": _toggle_pill,
                "on_toggle_dnd": _toggle_dnd,
                "on_toggle_wake": _toggle_wake,
                "on_stop": speaker.interrupt,
                "on_quit": _quit_from_tray,
            },
        )
    )
    tray.start()
    return tray
