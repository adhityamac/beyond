"""Tests for AgentLoop streaming sentence-sink and AgentSession integration."""

from __future__ import annotations

from beyond.agent.loop import AgentLoop
from beyond.core.types import LLMChunk
from beyond.tools.meta import ToolDispatcher
from tests.fakes import FakeLLM


def test_agent_loop_streaming_sentence_sink_and_states() -> None:
    """AgentLoop streams sentences from ports.LLM to on_sentence and emits states."""
    llm = FakeLLM([
        [
            LLMChunk(content="<think>plan</think>First "),
            LLMChunk(content="sentence. Second "),
            LLMChunk(content="sentence.", done=True),
        ]
    ])
    spoken: list[str] = []
    states: list[str] = []

    res = AgentLoop(
        llm,
        ToolDispatcher({}),
        on_sentence=spoken.append,
        on_state=states.append,
    ).run_turn([{"role": "user", "content": "Speak"}])

    assert res.text == "First sentence. Second sentence."
    assert spoken == ["First sentence.", "Second sentence."]
    assert states == ["thinking", "speaking", "idle"]
