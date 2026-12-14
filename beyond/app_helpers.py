"""UI and lifecycle helpers for :mod:`beyond.app`."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import inspect
import queue
import threading
from dataclasses import dataclass
from typing import Any

from beyond.core.events import EventBus, StateChanged
from beyond.core.state import InvalidStateTransition, VoiceState, VoiceStateMachine


@dataclass
class AppRuntime:
    """Assembled runtime subsystems for an interactive Beyond session."""

    config: Any
    logger: Any
    memory: Any
    kb: Any
    speaker: Any
    pill: Any
    using_qt_hud: bool
    event_bus: EventBus
    timer_manager: Any
    proactive_engine: Any
    mcp_clients: list[Any]
    brain: Any
    speech_input: Any
    tray: Any
    stop_requested: threading.Event
    turn_queue: queue.Queue[tuple[str, str]]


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


def _try_setattr(obj: Any, attr: str, value: Any) -> None:
    try:
        setattr(obj, attr, value)
    except Exception:
        pass


def apply_mic_mute(speech_input: Any, muted: bool, *, logger: Any = None) -> bool:
    """Pause or resume microphone capture on ``speech_input`` cleanly."""
    state = bool(muted)
    if speech_input is not None:
        set_muted = getattr(speech_input, "set_muted", None)
        if callable(set_muted):
            set_muted(state)
        _try_setattr(speech_input, "muted", state)
        if hasattr(speech_input, "wake_enabled"):
            saved = getattr(speech_input, "_saved_wake_enabled", None)
            if state:
                if saved is None:
                    _try_setattr(speech_input, "_saved_wake_enabled", bool(speech_input.wake_enabled))
                _try_setattr(speech_input, "wake_enabled", False)
            elif saved is not None:
                _try_setattr(speech_input, "wake_enabled", bool(saved))
                _try_setattr(speech_input, "_saved_wake_enabled", None)
    if logger is not None:
        logger.info("mic_mute %s", "muted" if state else "unmuted")
    return state


def make_mute_handler(
    *,
    speech_input: Any = None,
    speech_ref: dict[str, Any] | None = None,
    pill: Any = None,
    on_mute: Callable[[bool], None] | None = None,
    logger: Any = None,
) -> Callable[[bool], None]:
    """Build a mute toggle callback that updates ``SpeechInput`` and UI state."""

    def _on_mute(muted: bool) -> None:
        state = bool(muted)
        target = speech_ref.get("speech_input") if speech_ref is not None else speech_input
        apply_mic_mute(target, state, logger=logger)
        if pill is not None and callable(getattr(pill, "set_muted", None)):
            pill.set_muted(state)
        if on_mute is not None:
            on_mute(state)

    return _on_mute


def bind_hud_mute(pill: Any, speech_input: Any, *, logger: Any = None) -> Callable[[bool], None]:
    """Bind ``speech_input`` to an existing HUD/pill mute handler and return it."""
    if pill is not None and isinstance(getattr(pill, "_speech_ref", None), dict):
        pill._speech_ref["speech_input"] = speech_input
        existing = getattr(pill, "_on_mute", None)
        if callable(existing):
            return existing
    handler = make_mute_handler(speech_input=speech_input, pill=pill, logger=logger)
    if pill is not None:
        if callable(getattr(pill, "set_on_mute", None)):
            pill.set_on_mute(handler)
        elif hasattr(pill, "_on_mute"):
            pill._on_mute = handler
    return handler


def start_pill_or_hud(
    *,
    config: Any,
    args: argparse.Namespace,
    speaker: Any,
    turn_queue: queue.Queue[tuple[str, str]],
    beyond_hud_cls: Any,
    status_pill_cls: Any,
    default_status_pill: Any,
    speech_input: Any = None,
    on_mute: Callable[[bool], None] | None = None,
) -> tuple[Any, bool]:
    """Start either the Qt HUD or fallback StatusPill if enabled."""
    if not getattr(config, "pill_enabled", True) or args.text or args.no_pill:
        return None, False
    speech_ref: dict[str, Any] = {"speech_input": speech_input}
    mute_handler = make_mute_handler(speech_ref=speech_ref, on_mute=on_mute)

    if beyond_hud_cls is not None and status_pill_cls is default_status_pill:
        def _on_hud_text(text: str) -> None:
            if speaker is not None:
                speaker.interrupt()
            turn_queue.put(("text", text))

        def _on_hud_confirm(approved: bool) -> None:
            if speaker is not None:
                speaker.interrupt()
            turn_queue.put(("text", "yes" if approved else "no"))

        base_dir = getattr(config, "base_dir", None)
        cfg_path = getattr(args, "config", None) or (
            Path(base_dir) / "config.toml" if base_dir is not None else None
        )
        bak_dir = Path(base_dir) / "backups" if base_dir is not None else None
        plugins_dir = Path(base_dir) / "plugins" if base_dir is not None else None
        hud_kwargs = compatible_kwargs(
            beyond_hud_cls,
            {
                "on_interrupt": speaker.interrupt,
                "on_stop": speaker.interrupt,
                "on_text": _on_hud_text,
                "on_confirm": _on_hud_confirm,
                "on_mute": mute_handler,
                "enabled": True,
                "title": config.name,
                "config": config,
                "config_path": cfg_path,
                "backup_dir": bak_dir,
                "plugins_dir": plugins_dir,
                "search_root": base_dir,
            },
        )
        pill = beyond_hud_cls(**hud_kwargs)
        _try_setattr(pill, "_speech_ref", speech_ref)
        pill.start()
        return pill, getattr(pill, "_widget", None) is not None
    if status_pill_cls is not None:
        pill_kwargs = compatible_kwargs(
            status_pill_cls,
            {"on_interrupt": speaker.interrupt, "on_stop": speaker.interrupt, "on_mute": mute_handler, "enabled": True, "title": config.name},
        )
        pill = status_pill_cls(**pill_kwargs)
        _try_setattr(pill, "_speech_ref", speech_ref)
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

    mute_handler = bind_hud_mute(pill, speech_input)

    tray = tray_cls(
        **compatible_kwargs(
            tray_cls,
            {
                "enabled": True,
                "on_toggle_pill": _toggle_pill,
                "on_toggle_dnd": _toggle_dnd,
                "on_toggle_wake": _toggle_wake,
                "on_mute": mute_handler,
                "on_stop": speaker.interrupt,
                "on_quit": _quit_from_tray,
            },
        )
    )
    tray.start()
    return tray


def cleanup_runtime(runtime: AppRuntime, history: list[dict[str, Any]] | None = None) -> None:
    """Close an assembled ``AppRuntime`` in reverse dependency order."""
    cleanup_resources(
        mcp_clients=runtime.mcp_clients,
        tray=runtime.tray,
        proactive_engine=runtime.proactive_engine,
        pill=runtime.pill,
        timer_manager=runtime.timer_manager,
        speaker=runtime.speaker,
        memory=runtime.memory,
        kb=runtime.kb,
        history=history,
    )


def cleanup_resources(
    *,
    mcp_clients: list[Any],
    tray: Any = None,
    proactive_engine: Any = None,
    pill: Any = None,
    timer_manager: Any = None,
    speaker: Any = None,
    memory: Any = None,
    kb: Any = None,
    history: list[dict[str, Any]] | None = None,
) -> None:
    """Close runtime subsystems in reverse dependency order and save session summary."""
    for client in mcp_clients:
        try:
            client.close()
        except Exception:
            pass
    for obj, method in (
        (tray, "stop"),
        (proactive_engine, "stop"),
        (pill, "close"),
        (timer_manager, "shutdown"),
        (speaker, "close"),
        (memory, "close"),
    ):
        if obj is not None:
            getattr(obj, method)()
    if kb is not None:
        try:
            if history and (summary := summarize_history(history)):
                turns_count = sum(1 for m in history if m.get("role") == "user")
                kb.save_session_summary(summary=summary, turns_count=turns_count, embed=False)
        except Exception:
            pass
        finally:
            kb.close()
