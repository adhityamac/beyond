"""Application entrypoint, CLI parsing, and main interaction loop for Beyond."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import keyboard
import ollama
import sounddevice as sd

from beyond.brain import BeyondBrain, detect_capabilities, pick_model
from beyond.config import load_config
from beyond.memory import MemoryStore, make_memory_tools
from beyond.timers import TimerManager
from beyond.tools.registry import build_tool_registry
from beyond.voice_in import SpeechInput
from beyond.voice_out import Speaker

__all__ = ["main", "parse_args"]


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
        "--list-devices",
        action="store_true",
        help="Print available audio input/output devices and exit.",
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

    config = load_config(config_path=args.config)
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
    speaker: Any = None
    timer_manager: Any = None

    try:
        memory = MemoryStore(
            db_path=config.memory_db_path,
            legacy_json_path=config.memory_json_path,
            embed_model=config.embed_model,
            dedup_threshold=config.memory_dedup_threshold,
        )
        speaker = Speaker(
            voice=config.voice,
            tts_rate=config.tts_rate,
            name=config.name,
        )

        def on_timer_fire(label: str) -> None:
            speaker.say(f"Timer done: {label}.")

        timer_manager = TimerManager(on_fire=on_timer_fire)
        memory_tools = make_memory_tools(memory)
        tools = build_tool_registry(
            apps=config.apps,
            allowed_dirs=config.allowed_search_dirs,
            timer_manager=timer_manager,
            memory_tools=memory_tools,
        )
        brain = BeyondBrain(
            config=config,
            memory=memory,
            speaker=speaker,
            tools=tools,
            tools_enabled=tools_enabled,
            think_off=think_off,
        )

        keyboard.add_hotkey("esc", speaker.interrupt)

        speech_input: Any = None
        if not args.text:
            print("Loading speech models (first run downloads them)...")
            speech_input = SpeechInput(
                stt_size=config.stt_size,
                wake_word=config.wake_word,
                wake_enabled=config.wake_enabled,
                hotkey=config.hotkey,
                sample_rate=config.sample_rate,
                speech_rms=config.speech_rms,
            )
            speech_input.load_models()

        history: list[dict[str, Any]] = []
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

        try:
            while True:
                if args.text:
                    text = input("You: ").strip()
                else:
                    text = speech_input.listen_text().strip()
                    if text:
                        print(f"You: {text}")
                if not text:
                    continue
                brain.think(history, text)
                speaker.wait_idle()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
    finally:
        if timer_manager is not None:
            timer_manager.shutdown()
        if speaker is not None:
            speaker.close()
        if memory is not None:
            memory.close()

    return 0
