"""Pytest-compatible evaluation harness for Beyond core behaviors."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beyond.brain import BeyondBrain  # noqa: E402
from beyond.memory import MemoryStore  # noqa: E402
from beyond.safety import CONFIRM_PREFIX, ActionTier, classify_tool_tier  # noqa: E402
from beyond.tools.files_extra import make_file_extra_tools  # noqa: E402


class _EvalSpeaker:
    """Speaker stub that records spoken sentences and timestamps."""

    def __init__(self) -> None:
        self.gen = 0
        self.events: list[tuple[str, float, str]] = []
        self.spoken: list[str] = []

    def current_generation(self) -> int:
        return self.gen

    def is_interrupted(self, gen_id: int) -> bool:
        return gen_id != self.gen

    def say(self, text: str) -> int:
        self.spoken.append(text)
        self.events.append(("say", time.perf_counter(), text))
        return self.gen


class _EvalMemory:
    """Minimal MemoryStore stub for BeyondBrain evaluation."""

    def __init__(self, facts: list[str] | None = None) -> None:
        self._facts = list(facts or [])

    def top_relevant(self, query: str, k: int = 6) -> list[str]:
        return self._facts[:k]


def _make_config(**overrides: object) -> SimpleNamespace:
    defaults: dict[str, object] = {
        "name": "Beyond",
        "model": "qwen35-abl-32k",
        "keep_alive": "20m",
        "num_ctx": 32768,
        "max_history": 20,
        "top_k_memories": 6,
        "max_tool_rounds": 10,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _chunk(content: str = "", tool_calls: list[object] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls or [])
    )


def _tool_call(name: str, arguments: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


# 1. Zero pre-tool narration prompt compliance & direct tool dispatch latency


def test_eval_zero_pre_tool_narration_prompt_compliance() -> None:
    """Verify BeyondBrain.system_prompt enforces immediate tool calls and safety gates."""
    brain = BeyondBrain(
        config=_make_config(),
        memory=_EvalMemory(["User prefers concise answers."]),
        speaker=_EvalSpeaker(),
        tools={},
    )
    prompt = brain.system_prompt("open notepad")

    assert "no introductory text" in prompt.lower()
    assert "immediately" in prompt.lower()
    assert "confirm_required" in prompt.lower()
    assert "confirm=true" in prompt.lower()


def test_eval_direct_tool_dispatch_latency_and_no_pre_tool_speech() -> None:
    """Verify direct tool dispatch has zero pre-tool speech and low dispatch latency."""
    speaker = _EvalSpeaker()
    timeline: list[tuple[str, float, str]] = []
    round_idx = 0

    def get_time() -> str:
        timeline.append(("tool", time.perf_counter(), "get_time"))
        return "2:15 PM"

    def fake_chat(**kwargs: Any):
        nonlocal round_idx
        round_idx += 1
        if round_idx == 1:
            # Model emits optional hidden <think> and an immediate tool call with no spoken intro.
            yield _chunk(content="<think>need time</think>", tool_calls=[_tool_call("get_time", {})])
        else:
            yield _chunk(content="It is 2:15 PM.")

    brain = BeyondBrain(
        config=_make_config(),
        memory=_EvalMemory(),
        speaker=speaker,
        tools={"get_time": get_time},
        chat_fn=fake_chat,
    )

    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    reply = brain.think(history, "What time is it?")
    elapsed = time.perf_counter() - t0

    assert reply == "It is 2:15 PM."
    assert speaker.spoken == ["It is 2:15 PM."]
    # Tool executed strictly before any speaker.say() call.
    assert len(timeline) == 1
    assert len(speaker.events) == 1
    assert timeline[0][1] < speaker.events[0][1]
    # Direct dispatch overhead should be well under 250ms in-process.
    assert elapsed < 0.25


# 2. Semantic memory recall ranking


def _semantic_embed(text: str) -> np.ndarray:
    """Deterministic 4-D semantic cluster embedder for eval tests."""
    t = text.lower()
    vec = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    if any(w in t for w in ("coffee", "espresso", "latte", "drink")):
        vec[0] += 1.0
    if any(w in t for w in ("python", "pytest", "code", "coding")):
        vec[1] += 1.0
    if any(w in t for w in ("meeting", "calendar", "dentist", "schedule")):
        vec[2] += 1.0
    if any(w in t for w in ("jazz", "music", "guitar", "playlist")):
        vec[3] += 1.0
    return vec / np.linalg.norm(vec)


def test_eval_semantic_memory_recall_ranking(tmp_path: Path) -> None:
    """Verify MemoryStore ranks semantically closest memories first and falls back cleanly."""
    store = MemoryStore(
        db_path=tmp_path / "eval_memory.db",
        embed_fn=_semantic_embed,
    )
    try:
        store.remember("User enjoys listening to jazz guitar playlists.", category="music")
        store.remember("User has a dentist appointment on Friday.", category="schedule")
        store.remember("User drinks oat milk espresso every morning.", category="food")
        store.remember("User writes Python code with pytest.", category="work")

        coffee_hits = store.recall("morning latte drink", limit=4)
        assert len(coffee_hits) == 4
        assert "espresso" in coffee_hits[0]["fact"]
        assert coffee_hits[0]["score"] > coffee_hits[1]["score"]

        code_hits = store.recall("pytest coding", limit=2)
        assert "Python" in code_hits[0]["fact"]

        top_facts = store.top_relevant("jazz music", k=2)
        assert any("jazz" in fact for fact in top_facts)
    finally:
        store.close()


def test_eval_memory_keyword_fallback_ranking(tmp_path: Path) -> None:
    """Verify MemoryStore falls back to keyword overlap when embeddings fail."""
    def _broken_embed(text: str) -> list[float]:
        raise RuntimeError("embedding model offline")

    store = MemoryStore(
        db_path=tmp_path / "eval_fallback.db",
        embed_fn=_broken_embed,
    )
    try:
        store.remember("User prefers dark mode in VS Code.")
        store.remember("User lives in Seattle.")
        hits = store.recall("Seattle weather", limit=2)
        assert hits[0]["fact"] == "User lives in Seattle."
        assert hits[0]["score"] > hits[1]["score"]
    finally:
        store.close()


# 3. Multi-step tool chaining + CONFIRM_REQUIRED safety gate behavior


def test_eval_safety_tier_classification() -> None:
    """Verify tiered action safety classification across destructive and safe actions."""
    assert classify_tool_tier("delete_file", {"path": "a.txt"}) is ActionTier.CONFIRM_REQUIRED
    assert classify_tool_tier("close_window", {"title": "Notepad"}) is ActionTier.CONFIRM_REQUIRED
    assert (
        classify_tool_tier("system_power", {"action": "shutdown"})
        is ActionTier.CONFIRM_REQUIRED
    )
    assert classify_tool_tier("system_power", {"action": "lock"}) is ActionTier.SAFE_AUTO
    assert classify_tool_tier("move_file", {"overwrite": True}) is ActionTier.CONFIRM_REQUIRED
    assert classify_tool_tier("move_file", {"overwrite": False}) is ActionTier.SAFE_AUTO
    assert classify_tool_tier("write_note", {"title": "todo"}) is ActionTier.SAFE_AUTO


def test_eval_multistep_tool_chain_with_confirm_required_gate(tmp_path: Path) -> None:
    """Verify multi-step chaining executes safe steps, halts on CONFIRM_REQUIRED, then completes on confirm=True."""
    create_folder, move_file, write_note, delete_file = make_file_extra_tools([tmp_path])
    tools = {
        "create_folder": create_folder,
        "move_file": move_file,
        "write_note": write_note,
        "delete_file": delete_file,
    }
    target_file = tmp_path / "scratch.txt"
    target_file.write_text("temporary", encoding="utf-8")

    observed_tool_messages: list[str] = []
    call_step = 0

    def fake_chat(**kwargs: Any):
        nonlocal call_step
        call_step += 1
        msgs = kwargs["messages"]
        if msgs and msgs[-1].get("role") == "tool":
            observed_tool_messages.append(msgs[-1]["content"])

        if call_step == 1:
            # Step 1: safe action (create_folder)
            yield _chunk(tool_calls=[_tool_call("create_folder", {"path": str(tmp_path / "archive")})])
        elif call_step == 2:
            # Step 2: destructive action without confirm=True
            yield _chunk(tool_calls=[_tool_call("delete_file", {"path": str(target_file)})])
        elif call_step == 3:
            # Model sees CONFIRM_REQUIRED and asks user instead of proceeding
            assert observed_tool_messages[-1].startswith(CONFIRM_PREFIX)
            yield _chunk(content="Do you want me to permanently delete scratch.txt?")
        elif call_step == 4:
            # Follow-up turn after user confirms: retry with confirm=True
            yield _chunk(
                tool_calls=[
                    _tool_call("delete_file", {"path": str(target_file), "confirm": True})
                ]
            )
        else:
            yield _chunk(content="Deleted scratch.txt.")

    speaker = _EvalSpeaker()
    brain = BeyondBrain(
        config=_make_config(),
        memory=_EvalMemory(),
        speaker=speaker,
        tools=tools,
        chat_fn=fake_chat,
    )
    history: list[dict[str, Any]] = []

    # Turn 1: creates archive folder, hits CONFIRM_REQUIRED on delete_file, asks user.
    reply1 = brain.think(history, "Create an archive folder and delete scratch.txt.")
    assert (tmp_path / "archive").is_dir()
    assert target_file.exists(), "File must NOT be deleted before confirmation"
    assert "delete scratch.txt" in reply1.lower()

    # Turn 2: user confirms, delete_file runs with confirm=True and removes the file.
    reply2 = brain.think(history, "Yes, go ahead.")
    assert not target_file.exists(), "File should be deleted after confirm=True"
    assert reply2 == "Deleted scratch.txt."
