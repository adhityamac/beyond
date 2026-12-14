"""Unit tests for beyond.brain."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import ollama
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beyond.brain import BeyondBrain, detect_capabilities, pick_model  # noqa: E402


class FakeSpeaker:
    """Minimal Speaker stub with generation-counter interruption tracking."""

    def __init__(self, interrupt_on_say_call: int | None = None) -> None:
        self.gen = 0
        self.spoken: list[str] = []
        self.interrupt_on_say_call = interrupt_on_say_call

    def current_generation(self) -> int:
        return self.gen

    def is_interrupted(self, gen_id: int) -> bool:
        return gen_id != self.gen

    def say(self, text: str) -> int:
        self.spoken.append(text)
        if self.interrupt_on_say_call is not None and len(self.spoken) >= self.interrupt_on_say_call:
            self.gen += 1
        return self.gen

    def interrupt(self) -> None:
        self.gen += 1


class FakeMemory:
    """Minimal MemoryStore stub recording top_relevant queries."""

    def __init__(self, facts: list[str] | None = None) -> None:
        self.facts = facts if facts is not None else []
        self.queries: list[tuple[str, int]] = []

    def top_relevant(self, query: str, k: int = 6) -> list[str]:
        self.queries.append((query, k))
        return list(self.facts[:k])


def _make_config(**overrides: object) -> SimpleNamespace:
    defaults: dict[str, object] = {
        "name": "Beyond",
        "model": "qwen35-abl-32k",
        "keep_alive": "20m",
        "num_ctx": 32768,
        "max_history": 20,
        "top_k_memories": 6,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _chunk(content: str = "", tool_calls: list[object] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls or [])
    )


def _tool_call(name: str, arguments: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


# --------------------------- pick_model ---------------------------


def test_pick_model_exact_and_latest_match() -> None:
    listed = SimpleNamespace(models=[SimpleNamespace(model="qwen35-abl-32k:latest")])
    assert pick_model("qwen35-abl-32k", list_fn=lambda: listed) == "qwen35-abl-32k"

    exact = SimpleNamespace(models=[SimpleNamespace(model="custom-model")])
    assert pick_model("custom-model", explicit=True, list_fn=lambda: exact) == "custom-model"


def test_pick_model_explicit_missing_raises_system_exit() -> None:
    listed = SimpleNamespace(models=[SimpleNamespace(model="qwen3.5:4b")])
    with pytest.raises(SystemExit, match="missing-model"):
        pick_model("missing-model", explicit=True, list_fn=lambda: listed)


def test_pick_model_fallback_prefers_qwen35_4b() -> None:
    listed = SimpleNamespace(
        models=[
            SimpleNamespace(model="llama3:8b"),
            SimpleNamespace(model="qwen3.5:9b"),
            SimpleNamespace(model="qwen3.5:4b"),
        ]
    )
    assert pick_model("qwen35-abl-32k", explicit=False, list_fn=lambda: listed) == "qwen3.5:4b"


def test_pick_model_no_qwen35_raises_system_exit() -> None:
    listed = SimpleNamespace(models=[SimpleNamespace(model="llama3:8b")])
    with pytest.raises(SystemExit, match="No Qwen 3.5 model found"):
        pick_model("qwen35-abl-32k", explicit=False, list_fn=lambda: listed)


# ----------------------- detect_capabilities ----------------------


def test_detect_capabilities_parses_tools_and_thinking() -> None:
    assert detect_capabilities(
        "m", show_fn=lambda _: SimpleNamespace(capabilities=["completion", "tools", "thinking"])
    ) == (True, True)
    assert detect_capabilities(
        "m", show_fn=lambda _: SimpleNamespace(capabilities=["completion", "tools"])
    ) == (True, False)
    assert detect_capabilities(
        "m", show_fn=lambda _: SimpleNamespace(capabilities=["completion"])
    ) == (False, False)


def test_detect_capabilities_empty_or_error_defaults_true() -> None:
    assert detect_capabilities("m", show_fn=lambda _: SimpleNamespace(capabilities=[])) == (
        True,
        True,
    )

    def broken(_: str) -> object:
        raise RuntimeError("offline")

    assert detect_capabilities("m", show_fn=broken) == (True, True)


# -------------------------- BeyondBrain ---------------------------


def test_system_prompt_uses_top_relevant_memories() -> None:
    mem = FakeMemory(["User likes tea", "User uses VS Code"])
    cfg = _make_config(top_k_memories=4)
    brain = BeyondBrain(cfg, mem, FakeSpeaker(), tools={})

    prompt = brain.system_prompt("brew something")

    assert mem.queries == [("brew something", 4)]
    assert "- User likes tea" in prompt
    assert "- User uses VS Code" in prompt
    assert "Current date and time:" in prompt


def test_think_streams_sentences_strips_think_tags_and_updates_history() -> None:
    speaker = FakeSpeaker()
    mem = FakeMemory()
    cfg = _make_config()

    def chat_fn(**kwargs: object):
        assert kwargs["think"] is False
        yield _chunk("<think>internal ")
        yield _chunk("reasoning</think>Hello there. ")
        yield _chunk("How is it going?")

    brain = BeyondBrain(cfg, mem, speaker, tools={}, think_off=True, chat_fn=chat_fn)
    history: list[dict[str, object]] = []

    reply = brain.think(history, "Hi")

    assert reply == "Hello there. How is it going?"
    assert speaker.spoken == ["Hello there.", "How is it going?"]
    assert history == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there. How is it going?"},
    ]


def test_think_falls_back_when_think_parameter_unsupported() -> None:
    speaker = FakeSpeaker()
    calls: list[dict[str, object]] = []

    def chat_fn(**kwargs: object):
        calls.append(dict(kwargs))
        if "think" in kwargs:
            raise ollama.ResponseError("think toggle not supported")
        return iter([_chunk("Fallback worked.")])

    brain = BeyondBrain(
        _make_config(), FakeMemory(), speaker, tools={}, think_off=True, chat_fn=chat_fn
    )
    history: list[dict[str, object]] = []

    reply = brain.think(history, "Test")

    assert reply == "Fallback worked."
    assert brain.think_off is False
    assert "think" in calls[0]
    assert "think" not in calls[1]


def test_think_runs_tools_and_catches_tool_exceptions() -> None:
    speaker = FakeSpeaker()
    seen_messages: list[list[dict[str, object]]] = []
    round_num = 0

    def broken_tool(arg: str) -> str:
        raise ValueError(f"bad {arg}")

    def ok_tool(x: int) -> str:
        return f"sum={x + 1}"

    def chat_fn(**kwargs: object):
        nonlocal round_num
        round_num += 1
        seen_messages.append(list(kwargs["messages"]))  # type: ignore[arg-type]
        if round_num == 1:
            return iter(
                [
                    _chunk(
                        "Checking now. ",
                        tool_calls=[
                            _tool_call("broken_tool", {"arg": "foo"}),
                            _tool_call("ok_tool", {"x": 2}),
                            _tool_call("missing_tool", {}),
                        ],
                    )
                ]
            )
        return iter([_chunk("All done.")])

    brain = BeyondBrain(
        _make_config(),
        FakeMemory(),
        speaker,
        tools={"broken_tool": broken_tool, "ok_tool": ok_tool},
        chat_fn=chat_fn,
    )
    history: list[dict[str, object]] = []

    reply = brain.think(history, "Run tools")

    assert reply == "Checking now. All done."
    assert speaker.spoken == ["Checking now.", "All done."]
    tool_msgs = [m for m in seen_messages[1] if m["role"] == "tool"]
    assert [m["content"] for m in tool_msgs] == [
        "Tool 'broken_tool' failed: bad foo",
        "sum=3",
        "Unknown tool: missing_tool",
    ]


def test_think_caps_tool_rounds_at_four() -> None:
    speaker = FakeSpeaker()
    rounds = 0

    def noop(step: int = 0) -> str:
        return f"ok-{step}"

    def chat_fn(**kwargs: object):
        nonlocal rounds
        rounds += 1
        return iter([_chunk(f"Step {rounds}. ", tool_calls=[_tool_call("noop", {"step": rounds})])])

    brain = BeyondBrain(
        _make_config(),
        FakeMemory(),
        speaker,
        tools={"noop": noop},
        chat_fn=chat_fn,
        max_tool_rounds=4,
    )
    history: list[dict[str, object]] = []

    reply = brain.think(history, "Loop")

    assert rounds == 4
    assert reply == "Step 1. Step 2. Step 3. Step 4."


def test_think_aborts_cleanly_on_speaker_interruption() -> None:
    speaker = FakeSpeaker(interrupt_on_say_call=1)
    tool_called = False

    def spy_tool() -> str:
        nonlocal tool_called
        tool_called = True
        return "done"

    def chat_fn(**kwargs: object):
        yield _chunk("First sentence. ")
        yield _chunk("Second sentence.", tool_calls=[_tool_call("spy_tool", {})])

    brain = BeyondBrain(
        _make_config(),
        FakeMemory(),
        speaker,
        tools={"spy_tool": spy_tool},
        chat_fn=chat_fn,
    )
    history: list[dict[str, object]] = []

    brain.think(history, "Interrupt me")

    assert speaker.spoken == ["First sentence."]
    assert tool_called is False


def test_think_speaks_fallback_when_reply_empty_and_not_interrupted() -> None:
    speaker = FakeSpeaker()

    def chat_fn(**kwargs: object):
        return iter([_chunk("<think>only thoughts</think>")])

    brain = BeyondBrain(_make_config(), FakeMemory(), speaker, tools={}, chat_fn=chat_fn)
    history: list[dict[str, object]] = []

    reply = brain.think(history, "Hello?")

    assert reply == ""
    assert speaker.spoken == ["Sorry, could you say that again?"]
    assert history[-1] == {"role": "assistant", "content": "(no reply)"}


def test_system_prompt_forbids_pre_tool_narration() -> None:
    brain = BeyondBrain(_make_config(), FakeMemory(), FakeSpeaker(), tools={})

    prompt = brain.system_prompt("open spotify")

    assert "When calling a tool, call it immediately with NO introductory text." in prompt
    assert "Only speak a brief 1-2 sentence confirmation after the tool result arrives." in prompt


def test_system_prompt_includes_multistep_and_confirmation_guidance() -> None:
    brain = BeyondBrain(_make_config(), FakeMemory(), FakeSpeaker(), tools={})

    prompt = brain.system_prompt("clean up desktop")

    assert "For multi-step tasks, execute safe steps in sequence" in prompt
    assert "CONFIRM_REQUIRED" in prompt
    assert "confirm=True" in prompt


def test_think_emits_thinking_speaking_idle_states() -> None:
    states: list[str] = []
    speaker = FakeSpeaker()

    def chat_fn(**kwargs: object):
        yield _chunk("First sentence. ")
        yield _chunk("Second sentence.")

    brain = BeyondBrain(
        _make_config(),
        FakeMemory(),
        speaker,
        tools={},
        chat_fn=chat_fn,
        on_state=states.append,
    )

    reply = brain.think([], "Hello")

    assert reply == "First sentence. Second sentence."
    assert states == ["thinking", "speaking", "idle"]


def test_think_emits_idle_on_error_and_ignores_on_state_exceptions() -> None:
    seen: list[str] = []

    def flaky_on_state(state: str) -> None:
        seen.append(state)
        raise RuntimeError("UI closed")

    def failing_chat(**kwargs: object):
        raise RuntimeError("ollama down")

    brain = BeyondBrain(
        _make_config(),
        FakeMemory(),
        FakeSpeaker(),
        tools={},
        chat_fn=failing_chat,
        on_state=flaky_on_state,
    )

    with pytest.raises(RuntimeError, match="ollama down"):
        brain.think([], "Ping")

    assert seen == ["thinking", "idle"]


def test_think_respects_custom_max_tool_rounds() -> None:
    speaker = FakeSpeaker()
    rounds = 0

    def noop() -> str:
        return "ok"

    def chat_fn(**kwargs: object):
        nonlocal rounds
        rounds += 1
        return iter([_chunk(f"Step {rounds}. ", tool_calls=[_tool_call("noop", {})])])

    brain = BeyondBrain(
        _make_config(),
        FakeMemory(),
        speaker,
        tools={"noop": noop},
        chat_fn=chat_fn,
        max_tool_rounds=2,
    )

    reply = brain.think([], "Loop")

    assert rounds == 2
    assert reply == "Step 1. Step 2."


def test_think_defaults_max_tool_rounds_to_ten_and_reads_config() -> None:
    speaker = FakeSpeaker()
    rounds = 0

    def noop(step: int = 0) -> str:
        return f"ok-{step}"

    def chat_fn(**kwargs: object):
        nonlocal rounds
        rounds += 1
        return iter([_chunk(f"Step {rounds}. ", tool_calls=[_tool_call("noop", {"step": rounds})])])

    brain_default = BeyondBrain(
        _make_config(), FakeMemory(), speaker, tools={"noop": noop}, chat_fn=chat_fn
    )
    assert brain_default.max_tool_rounds == 10
    brain_default.think([], "Loop default")
    assert rounds == 10

    rounds = 0
    brain_cfg = BeyondBrain(
        _make_config(max_tool_rounds=3),
        FakeMemory(),
        FakeSpeaker(),
        tools={"noop": noop},
        chat_fn=chat_fn,
    )
    assert brain_cfg.max_tool_rounds == 3
    brain_cfg.think([], "Loop cfg")
    assert rounds == 3
