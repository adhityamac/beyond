"""Runtime wiring helpers for JobManager, plugins, barge-in, and partial STT."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from beyond.agent._helpers import session_policy_bridge
from beyond.core.events import EventBus, StateChanged
from beyond.core.policy import TaintSource
from beyond.jobs import JobManager
from beyond.plugins.loader import (
    collect_plugin_tools,
    load_plugins,
    make_plugin_policy_fn,
)

__all__ = [
    "build_job_manager",
    "build_speech_input",
    "load_runtime_plugins",
    "wire_barge_in_state",
]


def load_runtime_plugins(
    config: Any,
    logger: Any = None,
) -> tuple[dict[str, Callable[..., Any]], Callable[..., Any] | None]:
    """Load allowlisted plugins from ``config`` and return ``(tools, policy_fn)``."""
    base_dir = getattr(config, "base_dir", None)
    plugins_dir = getattr(config, "plugins_dir", None) or (
        Path(base_dir) / "plugins" if base_dir is not None else None
    )
    if plugins_dir is None:
        return {}, None
    enabled_plugins = getattr(config, "enabled_plugins", None)
    try:
        loaded = load_plugins(Path(plugins_dir), enabled_plugins=enabled_plugins)
    except Exception as exc:
        if logger is not None:
            logger.warning("Failed to load plugins from %s: %s", plugins_dir, exc)
        return {}, None
    if not loaded:
        return {}, None

    plugin_tools = collect_plugin_tools(loaded)
    plugin_policy = make_plugin_policy_fn(loaded)

    def _combined_policy(
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        meta: Any = None,
        taint: Any = TaintSource.NONE,
        confirmed: bool = False,
    ) -> Any:
        if tool_name in plugin_tools:
            return plugin_policy(
                tool_name,
                args,
                meta=meta,
                taint=TaintSource.NONE if taint is None else taint,
                confirmed=confirmed,
            )
        return session_policy_bridge(
            tool_name,
            dict(args) if args is not None else {},
            meta=meta,
            taint=taint,
            confirmed=confirmed,
        )

    return plugin_tools, _combined_policy


def build_job_manager(event_bus: EventBus, speaker: Any) -> JobManager:
    """Create a session-scoped :class:`JobManager` wired to ``event_bus`` and ``speaker``."""
    state_box = {"idle": True}

    def _on_state_changed(event: StateChanged) -> None:
        state_box["idle"] = str(event.current).upper() == "IDLE"

    event_bus.subscribe(StateChanged, _on_state_changed)
    announce_fn = getattr(speaker, "say", None) if speaker is not None else None
    return JobManager(
        announce_fn=announce_fn if callable(announce_fn) else None,
        is_idle_fn=lambda: state_box["idle"],
        bus=event_bus,
    )


def wire_barge_in_state(event_bus: EventBus, speech_input: Any) -> None:
    """Subscribe ``speech_input.set_speaking`` to ``StateChanged`` events."""
    set_speaking = getattr(speech_input, "set_speaking", None) if speech_input is not None else None
    if not callable(set_speaking):
        return

    def _on_state_changed(event: StateChanged) -> None:
        set_speaking(str(event.current).upper() == "SPEAKING")

    event_bus.subscribe(StateChanged, _on_state_changed)


def build_speech_input(
    speech_input_cls: Any,
    config: Any,
    *,
    on_state: Any,
    pill: Any,
    speaker: Any,
    event_bus: EventBus,
) -> Any:
    """Instantiate ``speech_input_cls`` with barge-in and partial STT wired, then load models."""
    speech_input = speech_input_cls(
        stt_size=config.stt_size,
        wake_word=config.wake_word,
        wake_enabled=config.wake_enabled,
        hotkey=config.hotkey,
        sample_rate=config.sample_rate,
        speech_rms=config.speech_rms,
        vad_model_path=getattr(config, "vad_model_path", None),
        vad_threshold=getattr(config, "vad_threshold", 0.5),
        on_state=on_state,
        on_level=getattr(pill, "push_level", None),
        aec_enabled=getattr(config, "aec_enabled", True),
        barge_in_enabled=getattr(config, "barge_in_enabled", True),
        speaker=speaker,
        bus=event_bus,
    )
    wire_barge_in_state(event_bus, speech_input)
    speech_input.load_models()
    return speech_input
