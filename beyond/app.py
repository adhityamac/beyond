"""Application composition root and main interaction loop for Beyond."""

from __future__ import annotations

import argparse
import queue
import sys
import threading
from typing import Any

import keyboard
import ollama

from beyond.adapters.llm_cloud import HybridLLMAdapter
from beyond.adapters.llm_ollama import OllamaLLMAdapter
from beyond.agent.session import AgentSession
from beyond.app_helpers import (
    AppRuntime,
    build_state_dispatcher,
    cleanup_resources,
    cleanup_runtime,
    start_pill_or_hud,
    start_tray,
)
from beyond.app_wiring import build_job_manager, build_speech_input, load_runtime_plugins
from beyond.app_wiring_extras import (
    build_extra_runtime_tools,
    build_llm_adapter,
    env_flag,
    wire_optional_subsystems,
)
from beyond.brain import detect_capabilities, pick_model
from beyond.cli import parse_args
from beyond.config import load_config
from beyond.core.events import EventBus
from beyond.knowledge import KnowledgeBase
from beyond.learning import FeedbackStore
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

_DEFAULT_STATUS_PILL = StatusPill

try:
    from beyond.ui import BeyondHud
    from beyond.ui.session import attach_hud_events, run_hud_loop
except ImportError:
    BeyondHud = None  # type: ignore[assignment,misc]
    attach_hud_events = None  # type: ignore[assignment]
    run_hud_loop = None  # type: ignore[assignment]

__all__ = ["AppRuntime", "build_runtime", "main", "parse_args", "run_session"]


def build_runtime(config: Any, args: argparse.Namespace) -> AppRuntime:
    """Instantiate and wire all Beyond subsystems for a session."""
    logger = setup_logging(config.base_dir / "logs")
    if args.no_wake:
        config.wake_enabled = False

    model = pick_model(config.model, explicit=config.model_explicit)
    config.model = model
    tools_enabled, think_off = detect_capabilities(model)
    print(f"Model: {model}   tools={tools_enabled}   think_off={think_off}")
    if not tools_enabled:
        print("WARNING: model build has no tool-calling support, so tools are off. Use: ollama pull qwen3.5:4b")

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
    job_manager: Any = None
    local_server: Any = None
    telegram_bridge: Any = None
    mcp_clients: list[Any] = []
    stop_requested = threading.Event()
    turn_queue: queue.Queue[tuple[str, str]] = queue.Queue()

    try:
        memory = MemoryStore(
            db_path=config.memory_db_path,
            legacy_json_path=config.memory_json_path,
            embed_model=config.embed_model,
            dedup_threshold=config.memory_dedup_threshold,
        )
        kb = KnowledgeBase(db_path=config.knowledge_db_path, embed_model=config.embed_model)
        speaker = Speaker(
            voice=config.voice,
            tts_rate=config.tts_rate,
            name=config.name,
            tts_engine=getattr(config, "tts_engine", "auto"),
            local_tts_model=getattr(config, "local_tts_model", None),
            local_tts_voices=getattr(config, "local_tts_voices", None),
        )
        event_bus = EventBus()
        job_manager = build_job_manager(event_bus, speaker)
        pill, using_qt_hud = start_pill_or_hud(
            config=config,
            args=args,
            speaker=speaker,
            turn_queue=turn_queue,
            beyond_hud_cls=BeyondHud,
            status_pill_cls=StatusPill,
            default_status_pill=_DEFAULT_STATUS_PILL,
            job_manager=job_manager,
        )

        if attach_hud_events is not None and pill is not None:
            attach_hud_events(event_bus, pill)
        on_state = build_state_dispatcher(event_bus, pill, logger)

        timer_manager = TimerManager(on_fire=lambda label: speaker.say(f"Timer done: {label}."))
        proactive_engine = ProactiveEngine(
            on_alert=speaker.say,
            on_state=on_state,
            timers_fn=timer_manager.list_timers,
            low_battery_threshold=getattr(config, "low_battery_threshold", 20),
            high_ram_threshold=getattr(config, "high_ram_threshold", 90),
            briefing_times=getattr(config, "briefing_times", ()),
        )
        memory_tools = make_memory_tools(memory)
        mcp_tools: dict[str, Any] = {}
        if mcp_servers := getattr(config, "mcp_servers", None):
            mcp_clients, mcp_tools = load_mcp_tools(mcp_servers)
        plugin_tools, plugin_policy_fn = load_runtime_plugins(config, logger)
        feedback_store = FeedbackStore()
        research_tools = build_extra_runtime_tools(feedback_store=feedback_store)
        tools = build_tool_registry(
            apps=config.apps,
            allowed_dirs=config.allowed_search_dirs,
            timer_manager=timer_manager,
            memory_tools=memory_tools,
            routines=getattr(config, "routines", {}),
            say_fn=speaker.say,
            vision_model=config.model,
            proactive_tools=make_proactive_tools(proactive_engine),
            knowledge_tools=make_knowledge_tools(kb, config.knowledge_dirs),
            research_tools=research_tools,
            extra_tools={**mcp_tools, **plugin_tools},
            browser_enabled=env_flag("BEYOND_BROWSER_ENABLED", default=bool(getattr(config, "browser_enabled", False))),
            connectors_enabled=env_flag("BEYOND_CONNECTORS_ENABLED", default=bool(getattr(config, "connectors_enabled", False))),
        )
        local_llm = OllamaLLMAdapter(model=model, num_ctx=8192, keep_alive=config.keep_alive)
        llm = build_llm_adapter(local_llm, hybrid_cls=HybridLLMAdapter, config=config)
        brain = AgentSession(
            llm=llm, config=config, memory=memory, speaker=speaker, tools=tools,
            tools_enabled=tools_enabled, think_off=think_off, bus=event_bus,
            on_state=on_state, max_tool_rounds=getattr(config, "max_tool_rounds", 10),
            policy_fn=plugin_policy_fn,
        )
        trace_store, local_server, telegram_bridge = wire_optional_subsystems(
            event_bus=event_bus, brain=brain, memory=memory, config=config,
            model=model, logger=logger, feedback_store=feedback_store,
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
            speech_input = build_speech_input(
                SpeechInput,
                config,
                on_state=on_state,
                pill=pill,
                speaker=speaker,
                event_bus=event_bus,
            )

        speaker.say(f"{config.name} online. What do you need?")
        speaker.wait_idle()
        if args.text:
            print("Text mode ready. Esc stops speech. Ctrl+C quits.")
        else:
            how = f"Hold {config.hotkey.upper()}" + (f" or say '{config.name}'" if config.wake_enabled else "") + " to talk"
            print(f"{how}. Esc stops speech. Ctrl+C quits.")

        if getattr(config, "tray_enabled", True) and not args.text and not args.no_tray:
            tray = start_tray(
                tray_cls=TrayController,
                config=config,
                pill=pill,
                proactive_engine=proactive_engine,
                speech_input=speech_input,
                speaker=speaker,
                stop_requested=stop_requested,
            )

        return AppRuntime(
            config=config,
            logger=logger,
            memory=memory,
            kb=kb,
            speaker=speaker,
            pill=pill,
            using_qt_hud=using_qt_hud,
            event_bus=event_bus,
            timer_manager=timer_manager,
            proactive_engine=proactive_engine,
            mcp_clients=mcp_clients,
            brain=brain,
            speech_input=speech_input,
            tray=tray,
            stop_requested=stop_requested,
            turn_queue=turn_queue,
            job_manager=job_manager,
            trace_store=trace_store,
            local_server=local_server,
            telegram_bridge=telegram_bridge,
        )
    except Exception:
        cleanup_resources(
            mcp_clients=mcp_clients,
            tray=tray,
            proactive_engine=proactive_engine,
            pill=pill,
            job_manager=job_manager,
            local_server=local_server,
            telegram_bridge=telegram_bridge,
            timer_manager=timer_manager,
            speaker=speaker,
            memory=memory,
            kb=kb,
        )
        raise


def run_session(runtime: AppRuntime, args: argparse.Namespace) -> int:
    """Run the interactive conversation loop and clean up all subsystems on exit."""
    history: list[dict[str, Any]] = []
    try:
        if getattr(runtime.config, "knowledge_dirs", None) and hasattr(runtime.kb, "start_background_index"):
            runtime.kb.start_background_index(runtime.config.knowledge_dirs)
        runtime.proactive_engine.start()
        try:
            if runtime.using_qt_hud and run_hud_loop is not None:
                run_hud_loop(
                    hud=runtime.pill,
                    turn_queue=runtime.turn_queue,
                    stop_requested=runtime.stop_requested,
                    speech_input=runtime.speech_input,
                    brain=runtime.brain,
                    speaker=runtime.speaker,
                    history=history,
                )
            else:
                while not runtime.stop_requested.is_set():
                    text = input("You: ").strip() if args.text else runtime.speech_input.listen_text().strip()
                    if text and not args.text:
                        print(f"You: {text}")
                    if runtime.stop_requested.is_set():
                        break
                    if not text:
                        continue
                    runtime.brain.think(history, text)
                    runtime.speaker.wait_idle()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
    finally:
        cleanup_runtime(runtime, history=history)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Initialize subsystems, run the conversation loop, and clean up on exit."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    config = load_config(config_path=args.config)
    runtime = build_runtime(config, args)
    return run_session(runtime, args)
