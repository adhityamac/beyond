"""Headless end-to-end tests using port-compliant fakes (no hardware or network)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beyond.brain import BeyondBrain  # noqa: E402
from beyond.core.types import LLMChunk, Message, ToolCall, ToolSpec  # noqa: E402
from beyond.ports import Embedder, LLM, Net, STT, TTS  # noqa: E402
from tests.fakes import FakeEmbedder, FakeLLM, FakeNet, FakeSTT, FakeTTS  # noqa: E402


class _FakeSpeaker:
    """Minimal speaker adapter forwarding spoken sentences to ``FakeTTS``."""

    def __init__(self, tts: FakeTTS) -> None:
        self._tts = tts
        self._gen = 0
        self.spoken: list[str] = []

    def current_generation(self) -> int:
        return self._gen

    def is_interrupted(self, gen_id: int) -> bool:
        return gen_id != self._gen

    def say(self, text: str) -> int:
        self.spoken.append(text)
        self._tts.synth(text)
        return self._gen


class _FakeMemory:
    """Minimal memory stub returning no prior facts."""

    def top_relevant(self, query: str, k: int = 6) -> list[str]:
        return []


def _make_llm_chat_fn(llm: FakeLLM) -> Any:
    """Adapt ``FakeLLM.stream`` into the ``chat_fn`` interface expected by ``BeyondBrain``."""

    def chat_fn(
        *,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        think: bool = False,
        **_: Any,
    ) -> Iterator[SimpleNamespace]:
        core_messages = [
            Message(
                role=str(m.get("role", "")),
                content=str(m.get("content", "")),
                tool_name=str(m.get("tool_name", "")),
            )
            for m in messages
        ]
        tool_specs = (
            [
                ToolSpec(
                    name=getattr(fn, "__name__", "tool"),
                    description="",
                    tier="safe",
                    group="general",
                )
                for fn in tools
            ]
            if tools is not None
            else None
        )
        for chunk in llm.stream(core_messages, tools=tool_specs, think=think):
            tc_objs = [
                SimpleNamespace(
                    function=SimpleNamespace(name=tc.name, arguments=dict(tc.arguments))
                )
                for tc in chunk.tool_calls
            ]
            yield SimpleNamespace(
                message=SimpleNamespace(content=chunk.content, tool_calls=tc_objs)
            )

    return chat_fn


def test_fakes_satisfy_port_protocols() -> None:
    """All reusable fakes satisfy their runtime-checkable ``beyond.ports`` protocols."""
    assert isinstance(FakeLLM(), LLM)
    assert isinstance(FakeSTT(), STT)
    assert isinstance(FakeTTS(), TTS)
    assert isinstance(FakeEmbedder(dim=4), Embedder)
    assert isinstance(FakeNet(is_online=True), Net)


def test_headless_turn_stt_tool_call_to_spoken_confirmation() -> None:
    """Verify full headless turn: FakeSTT -> BeyondBrain -> open_app tool -> FakeTTS."""
    stt = FakeSTT(["Open Notepad."])
    tts = FakeTTS()
    speaker = _FakeSpeaker(tts)
    llm = FakeLLM(
        [
            [
                LLMChunk(
                    tool_calls=(ToolCall(name="open_app", arguments={"app_name": "notepad"}),),
                    done=True,
                )
            ],
            [
                LLMChunk(content="Opened ", done=False),
                LLMChunk(content="Notepad for you.", done=True),
            ],
        ]
    )

    opened_apps: list[str] = []

    def open_app(app_name: str) -> str:
        opened_apps.append(app_name)
        return f"Opened {app_name}."

    states: list[str] = []
    config = SimpleNamespace(
        name="Beyond",
        model="fake-model",
        keep_alive="20m",
        num_ctx=4096,
        max_history=20,
        top_k_memories=6,
    )
    brain = BeyondBrain(
        config=config,
        memory=_FakeMemory(),
        speaker=speaker,
        tools={"open_app": open_app},
        chat_fn=_make_llm_chat_fn(llm),
        on_state=states.append,
    )

    user_text = stt.transcribe(b"fake-pcm-audio", language="en")
    history: list[dict[str, Any]] = []
    reply = brain.think(history, user_text)

    assert user_text == "Open Notepad."
    assert stt.calls == [(b"fake-pcm-audio", "en")]
    assert opened_apps == ["notepad"]
    assert reply == "Opened Notepad for you."
    assert speaker.spoken == ["Opened Notepad for you."]
    assert tts.spoken == ["Opened Notepad for you."]
    assert len(llm.calls) == 2
    assert any(
        m.role == "tool" and m.tool_name == "open_app" and m.content == "Opened notepad."
        for m in llm.calls[1]["messages"]
    )
    assert history == [
        {"role": "user", "content": "Open Notepad."},
        {"role": "assistant", "content": "Opened Notepad for you."},
    ]
    assert states[0] == "thinking"
    assert "speaking" in states
    assert states[-1] == "idle"
