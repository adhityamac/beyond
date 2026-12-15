"""Unified turn-queue and EventBus session runner for the PySide6 HUD."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

from beyond.core.events import (
    ConfirmationRequested,
    ConfirmationResolved,
    EventBus,
    StateChanged,
    ToolExecuted,
    TurnCompleted,
    TurnToken,
)


def attach_hud_events(bus: EventBus, hud: Any) -> None:
    """Subscribe a BeyondHud instance to streaming and confirmation events."""
    if hasattr(hud, "push_token"):
        bus.subscribe(
            TurnToken,
            lambda ev: hud.push_token(ev.text, role=ev.role, done=ev.done),
        )
    if hasattr(hud, "show_confirmation"):
        bus.subscribe(
            ConfirmationRequested,
            lambda ev: hud.show_confirmation(ev.tool_name, ev.args_summary, ev.timeout_s),
        )
    if hasattr(hud, "hide_confirmation"):
        bus.subscribe(
            ConfirmationResolved,
            lambda _ev: hud.hide_confirmation(),
        )
    if hasattr(hud, "set_tool_active"):
        def _on_tool(ev: ToolExecuted) -> None:
            hud.set_tool_active(True)
            if not ev.ok and hasattr(hud, "trigger_error"):
                hud.trigger_error()

        bus.subscribe(ToolExecuted, _on_tool)
    if hasattr(hud, "trigger_done"):
        def _on_turn_done(_ev: TurnCompleted) -> None:
            if hasattr(hud, "set_tool_active"):
                hud.set_tool_active(False)
            hud.trigger_done()

        bus.subscribe(TurnCompleted, _on_turn_done)
    if hasattr(hud, "trigger_wake"):
        def _on_state_changed(ev: StateChanged) -> None:
            if ev.previous == "idle" and ev.current == "listening":
                hud.trigger_wake()
            if ev.current != "thinking" and hasattr(hud, "set_tool_active"):
                hud.set_tool_active(False)

        bus.subscribe(StateChanged, _on_state_changed)


def run_hud_loop(
    *,
    hud: Any,
    turn_queue: queue.Queue[tuple[str, str]],
    stop_requested: threading.Event,
    speech_input: Any,
    brain: Any,
    speaker: Any,
    history: list[dict[str, Any]],
) -> None:
    """Run voice listener + brain worker threads alongside the Qt HUD main loop."""

    turn_done = threading.Event()
    turn_done.set()

    def _is_muted() -> bool:
        if speech_input is not None and bool(getattr(speech_input, "muted", False)):
            return True
        is_hud_muted = getattr(hud, "is_muted", None)
        return bool(is_hud_muted()) if callable(is_hud_muted) else False

    if speech_input is not None and getattr(hud, "_on_mute", None) is None:
        set_on_mute = getattr(hud, "set_on_mute", None)
        if callable(set_on_mute):
            def _session_mute(muted: bool) -> None:
                if callable(getattr(speech_input, "set_muted", None)):
                    speech_input.set_muted(bool(muted))
                else:
                    try:
                        setattr(speech_input, "muted", bool(muted))
                    except Exception:
                        pass

            set_on_mute(_session_mute)

    def _voice_worker() -> None:
        in_followup = False
        while not stop_requested.is_set():
            while not stop_requested.is_set() and not turn_done.wait(timeout=0.2):
                pass
            if stop_requested.is_set():
                break
            if speech_input is None or _is_muted():
                in_followup = False
                stop_requested.wait(0.05)
                continue
            try:
                if in_followup and hasattr(speech_input, "listen_followup"):
                    text = speech_input.listen_followup().strip()
                    if not text:
                        in_followup = False
                        continue
                else:
                    text = speech_input.listen_text().strip()
            except Exception:
                in_followup = False
                if stop_requested.is_set():
                    break
                continue
            if stop_requested.is_set():
                break
            if text:
                print(f"You: {text}")
                turn_done.clear()
                turn_queue.put(("voice", text))
                in_followup = True

    def _brain_worker() -> None:
        while not stop_requested.is_set():
            try:
                _source, text = turn_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if stop_requested.is_set() or not text:
                continue
            if _source != "voice":
                print(f"You: {text}")
            turn_done.clear()
            try:
                brain.think(history, text)
                speaker.wait_idle()
            except Exception as exc:
                print(f"Turn error: {exc}")
            finally:
                if speech_input is not None and callable(getattr(speech_input, "set_speaking", None)):
                    speech_input.set_speaking(False)
                turn_done.set()

    voice_thread = threading.Thread(
        target=_voice_worker, name="beyond-voice-listener", daemon=True
    )
    brain_thread = threading.Thread(
        target=_brain_worker, name="beyond-brain-worker", daemon=True
    )
    voice_thread.start()
    brain_thread.start()

    try:
        hud.exec_loop()
    finally:
        stop_requested.set()
        if speaker is not None:
            speaker.interrupt()
