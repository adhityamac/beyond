"""Unit tests for beyond.core.types, beyond.core.events, and beyond.ports."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from beyond.core.events import EventBus, StateChanged, ToolExecuted, TurnCompleted
from beyond.core.types import Audio, LLMChunk, Message, Plan, ToolCall, ToolResult, ToolSpec, Turn
from beyond.ports import Embedder, LLM, Net, STT, TTS


def test_core_types_are_frozen_dataclasses() -> None:
    call = ToolCall(name="open_app", arguments={"name": "notepad"}, call_id="1")
    res = ToolResult(name="open_app", output="Opened notepad.", ok=True)
    spec = ToolSpec(name="open_app", description="Open app", tier="ACT", group="system")
    msg = Message(role="user", content="open notepad", tool_calls=(call,))
    chunk = LLMChunk(content="Done.", done=True)
    audio = Audio(samples=b"", sample_rate=16000)
    plan = Plan(goal="Open notepad", steps=("open_app",))
    turn = Turn(user_text="open notepad", reply_text="Done.", tool_results=(res,))

    assert msg.tool_calls[0].name == "open_app"
    assert spec.timeout_s == 15.0
    assert chunk.done is True
    assert audio.sample_rate == 16000
    assert plan.steps == ("open_app",)
    assert turn.tainted is False

    with pytest.raises(FrozenInstanceError):
        call.name = "other"  # type: ignore[misc]


def test_event_bus_publishes_to_matching_subscribers() -> None:
    bus = EventBus()
    seen_states: list[StateChanged] = []
    seen_tools: list[ToolExecuted] = []

    bus.subscribe(StateChanged, seen_states.append)
    bus.subscribe(ToolExecuted, seen_tools.append)

    bus.publish(StateChanged(previous="IDLE", current="LISTENING"))
    bus.publish(ToolExecuted(tool_name="open_app", tier="ACT", decision="allow", ok=True))
    bus.publish(TurnCompleted(user_text="hi", reply_text="hey", tools_n=1, total_ms=50))

    assert len(seen_states) == 1
    assert seen_states[0].current == "LISTENING"
    assert len(seen_tools) == 1
    assert seen_tools[0].tool_name == "open_app"


def test_ports_protocols_runtime_checkable() -> None:
    class FakeLLM:
        def stream(self, messages, tools=None, *, think=False):
            yield LLMChunk(content="ok", done=True)

    class FakeSTT:
        def transcribe(self, audio, *, language="en"):
            return "hello"

    class FakeTTS:
        name = "fake"

        def available(self):
            return True

        def synth(self, text):
            return Audio(samples=b"", sample_rate=16000)

    class FakeEmbedder:
        def embed(self, texts):
            return [[0.0] for _ in texts]

    class FakeNet:
        def online(self):
            return False

    assert isinstance(FakeLLM(), LLM)
    assert isinstance(FakeSTT(), STT)
    assert isinstance(FakeTTS(), TTS)
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(FakeNet(), Net)
