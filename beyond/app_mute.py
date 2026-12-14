"""Mute wiring and signature-compatible kwargs helpers for :mod:`beyond.app_helpers`."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any


def compatible_kwargs(target: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Filter ``candidates`` to keyword parameters accepted by ``target``."""
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return dict(candidates)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def try_setattr(obj: Any, attr: str, value: Any) -> None:
    """Set ``attr`` on ``obj`` ignoring attribute errors on mocks/proxies."""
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
        try_setattr(speech_input, "muted", state)
        if hasattr(speech_input, "wake_enabled"):
            saved = getattr(speech_input, "_saved_wake_enabled", None)
            if state:
                if saved is None:
                    try_setattr(speech_input, "_saved_wake_enabled", bool(speech_input.wake_enabled))
                try_setattr(speech_input, "wake_enabled", False)
            elif saved is not None:
                try_setattr(speech_input, "wake_enabled", bool(saved))
                try_setattr(speech_input, "_saved_wake_enabled", None)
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
