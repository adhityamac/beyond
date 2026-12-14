"""Application entrypoint, CLI parsing, and main interaction loop for Beyond."""

from __future__ import annotations

import argparse
import inspect
import sys
import threading
from pathlib import Path
from typing import Any

import keyboard
import ollama
import sounddevice as sd

from beyond.autostart import install_startup, remove_startup
from beyond.brain import BeyondBrain, detect_capabilities, pick_model
from beyond.config import load_config
from beyond.core.events import EventBus, StateChanged
from beyond.core.state import InvalidStateTransition, VoiceState, VoiceStateMachine
from beyond.doctor import run_doctor
from beyond.knowledge import KnowledgeBase
from beyond.logging_setup import setup_logging
from beyond.memory import MemoryStore, make_memory_tools
from beyond.plugins.mcp_bridge import load_mcp_tools
from beyond.proactive import ProactiveEngine
from beyond.timers import TimerManager
from beyond.tools.knowledge_tools import make_knowledge_tools
from beyond.tools.proactive_tools import make_proactive_tools
from beyond.tools.registry import build_tool_registry
from beyond.tray import TrayController
from beyond.voice_in import SpeechInput
from beyond.voice_out import Speaker

try:
    from beyond.ui_pill import StatusPill
except ImportError:
    StatusPill = None  # type: ignore[assignment,misc]

__all__ = ["main", "parse_args"]


def _compatible_kwargs(target: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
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


def _build_state_dispatcher(bus: EventBus, pill: Any, logger: Any) -> Any:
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


def _summarize_history(history: list[dict[str, Any]], max_chars: int = 1000) -> str:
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
    parser.add_argument(
        "--text",
        action="store_true",
        help="Run in text mode (type instead of speaking).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to config.toml.",
    )
    parser.add_argument(
        "--no-wake",
        action="store_true",
        help="Disable wake-word detection in voice mode.",
    )
    parser.add_argument(
        "--no-pill",
        action="store_true",
        help="Disable the floating status pill overlay.",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="Disable the system tray icon.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Print available audio input/output devices and exit.",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run self-diagnostics and exit.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip slow network/model checks during --doctor.",
    )
    parser.add_argument(
        "--install-startup",
        action="store_true",
        help="Install Beyond into the Windows Startup folder and exit.",
    )
    parser.add_argument(
        "--remove-startup",
        action="store_true",
        help="Remove Beyond from the Windows Startup folder and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Initialize subsystems, run the conversation loop, and clean up on exit."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    if args.list_devices:
        print(sd.query_devices())
        return 0

    if args.install_startup:
        script_path = (
            Path(sys.argv[0]).resolve()
            if sys.argv and sys.argv[0]
            else Path(__file__).resolve()
        )
        launcher = install_startup(Path(sys.executable), script_path)
        print(f"Installed startup launcher: {launcher}")
        return 0

    if args.remove_startup:
        print(remove_startup())
        return 0

    config = load_config(config_path=args.config)
    if args.doctor:
        ok, report = run_doctor(config, quick=True) if args.quick else run_doctor(config)
        print(report)
        return 0 if ok else 1

    logger = setup_logging(config.base_dir / "logs")
    if args.no_wake:
        config.wake_enabled = False

    model = pick_model(config.model, explicit=config.model_explicit)
    config.model = model
    tools_enabled, think_off = detect_capabilities(model)
    print(f"Model: {model}   tools={tools_enabled}   think_off={think_off}")
    if not tools_enabled:
        print(
            "WARNING: this model build has no tool-calling support, so tools are off. "
            "Chat works, but for tools use the official one:  ollama pull qwen3.5:4b"
        )

    try:
        ollama.generate(model=model, keep_alive=config.keep_alive)
    except Exception as exc:
        print(f"(could not preload model: {exc})")

    memory: Any = None
    kb: Any = None
    speaker: Any = None
    timer_manager: Any = None
    pill: Any = None
    tray: Any = None
    proactive_engine: Any = None
    mcp_clients: list[Any] = []
    history: list[dict[str, Any]] = []
    stop_requested = threading.Event()

    try:
        memory = MemoryStore(
            db_path=config.memory_db_path,
            legacy_json_path=config.memory_json_path,
            embed_model=config.embed_model,
            dedup_threshold=config.memory_dedup_threshold,
        )
        kb = KnowledgeBase(
            db_path=config.knowledge_db_path,
            embed_model=config.embed_model,
        )
        speaker = Speaker(
            **_compatible_kwargs(
                Speaker,
                {
                    "voice": config.voice,
                    "tts_rate": config.tts_rate,
                    "name": config.name,
                    "tts_engine": getattr(config, "tts_engine", "auto"),
                    "local_tts_model": getattr(config, "local_tts_model", None),
                    "local_tts_voices": getattr(config, "local_tts_voices", None),
                },
            )
        )

        if (
            StatusPill is not None
            and getattr(config, "pill_enabled", True)
            and not args.text
            and not args.no_pill
        ):
            pill_kwargs = _compatible_kwargs(
                StatusPill,
                {
                    "on_interrupt": speaker.interrupt,
                    "on_stop": speaker.interrupt,
                    "enabled": True,
                    "title": config.name,
                },
            )
            pill = StatusPill(**pill_kwargs)
            pill.start()

        event_bus = EventBus()
        on_state = _build_state_dispatcher(event_bus, pill, logger)

        def on_timer_fire(label: str) -> None:
            speaker.say(f"Timer done: {label}.")

        timer_manager = TimerManager(on_fire=on_timer_fire)
        proactive_engine = ProactiveEngine(
            **_compatible_kwargs(
                ProactiveEngine,
                {
                    "on_alert": speaker.say,
                    "on_state": on_state,
                    "timers_fn": timer_manager.list_timers,
                    "low_battery_threshold": getattr(config, "low_battery_threshold", 20),
                    "high_ram_threshold": getattr(config, "high_ram_threshold", 90),
                    "briefing_times": getattr(config, "briefing_times", ()),
                },
            )
        )
        memory_tools = make_memory_tools(memory)
        mcp_tools: dict[str, Any] = {}
        mcp_servers = getattr(config, "mcp_servers", None)
        if mcp_servers:
            mcp_clients, mcp_tools = load_mcp_tools(mcp_servers)
        tool_kwargs = _compatible_kwargs(
            build_tool_registry,
            {
                "apps": config.apps,
                "allowed_dirs": config.allowed_search_dirs,
                "timer_manager": timer_manager,
                "memory_tools": memory_tools,
                "routines": getattr(config, "routines", {}),
                "say_fn": speaker.say,
                "vision_model": config.model,
                "proactive_tools": make_proactive_tools(proactive_engine),
                "knowledge_tools": make_knowledge_tools(kb, config.knowledge_dirs),
                "extra_tools": mcp_tools,
            },
        )
        tools = build_tool_registry(**tool_kwargs)
        brain = BeyondBrain(
            config=config,
            memory=memory,
            speaker=speaker,
            tools=tools,
            tools_enabled=tools_enabled,
            think_off=think_off,
            on_state=on_state,
            max_tool_rounds=getattr(config, "max_tool_rounds", 10),
        )

        keyboard.add_hotkey("esc", speaker.interrupt)
        if not args.text and getattr(config, "hotkey", None):
            try:
                keyboard.add_hotkey(config.hotkey, speaker.interrupt)
            except Exception:
                pass

        speech_input: Any = None
        if not args.text:
            print("Loading speech models (first run downloads them)...")
            speech_kwargs = _compatible_kwargs(
                SpeechInput,
                {
                    "stt_size": config.stt_size,
                    "wake_word": config.wake_word,
                    "wake_enabled": config.wake_enabled,
                    "hotkey": config.hotkey,
                    "sample_rate": config.sample_rate,
                    "speech_rms": config.speech_rms,
                    "vad_model_path": getattr(config, "vad_model_path", None),
                    "vad_threshold": getattr(config, "vad_threshold", 0.5),
                    "on_state": on_state,
                },
            )
            speech_input = SpeechInput(**speech_kwargs)
            speech_input.load_models()

        speaker.say(f"{config.name} online. What do you need?")
        speaker.wait_idle()
        if args.text:
            print("Text mode ready. Esc stops speech. Ctrl+C quits.")
        else:
            how = (
                f"Hold {config.hotkey.upper()}"
                + (f" or say '{config.name}'" if config.wake_enabled else "")
                + " to talk"
            )
            print(f"{how}. Esc stops speech. Ctrl+C quits.")

        if getattr(config, "tray_enabled", True) and not args.text and not args.no_tray:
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

            tray = TrayController(
                **_compatible_kwargs(
                    TrayController,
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

        if getattr(config, "knowledge_dirs", None) and hasattr(kb, "start_background_index"):
            kb.start_background_index(config.knowledge_dirs)
        proactive_engine.start()
        try:
            while not stop_requested.is_set():
                if args.text:
                    text = input("You: ").strip()
                else:
                    text = speech_input.listen_text().strip()
                    if text:
                        print(f"You: {text}")
                if stop_requested.is_set():
                    break
                if not text:
                    continue
                brain.think(history, text)
                speaker.wait_idle()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
    finally:
        for client in mcp_clients:
            try:
                client.close()
            except Exception:
                pass
        if tray is not None:
            tray.stop()
        if proactive_engine is not None:
            proactive_engine.stop()
        if pill is not None:
            pill.close()
        if timer_manager is not None:
            timer_manager.shutdown()
        if speaker is not None:
            speaker.close()
        if memory is not None:
            memory.close()
        if kb is not None:
            try:
                if history:
                    summary = _summarize_history(history)
                    if summary:
                        turns_count = sum(
                            1 for m in history if m.get("role") == "user"
                        )
                        kb_save_kwargs = _compatible_kwargs(
                            kb.save_session_summary,
                            {
                                "summary": summary,
                                "turns_count": turns_count,
                                "embed": False,
                            },
                        )
                        kb.save_session_summary(**kb_save_kwargs)
            except Exception:
                pass
            finally:
                kb.close()

    return 0
