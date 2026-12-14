"""Tests for beyond.fastpath deterministic zero-LLM fast-path."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from beyond.brain import BeyondBrain
from beyond.config import BeyondConfig
from beyond.fastpath import try_fastpath
from beyond.memory import MemoryStore


class _StubSpeaker:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def current_generation(self) -> int:
        return 0

    def is_interrupted(self, _gen: int) -> bool:
        return False

    def say(self, text: str) -> None:
        self.spoken.append(text)


@pytest.mark.parametrize(
    "prompt",
    [
        "what time is it",
        "What's the time?",
        "what's the date",
        "today's date",
    ],
)
def test_fastpath_time_and_date_bypass_llm(tmp_path: Path, prompt: str) -> None:
    def fail_chat(**_kw: object):
        raise AssertionError("LLM chat_fn must not be called for fast-path commands")

    mem = MemoryStore(db_path=tmp_path / "memory.db", embed_fn=lambda _t: [1.0, 0.0])
    try:
        speaker = _StubSpeaker()
        cfg = BeyondConfig(base_dir=tmp_path)
        brain = BeyondBrain(cfg, mem, speaker, {}, chat_fn=fail_chat)
        history: list[dict] = []

        t0 = time.perf_counter()
        reply = brain.think(history, prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert reply
        assert elapsed_ms < 100.0
        assert speaker.spoken == [reply]

        audit_rows = mem.recent_audit(limit=5)
        assert len(audit_rows) == 1
        assert audit_rows[0]["decision"] == "fastpath"
    finally:
        mem.close()


def test_fastpath_volume_lock_and_allowlisted_apps_bypass_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_chat(**_kw: object):
        raise AssertionError("LLM chat_fn must not be called for fast-path commands")

    def fail_router(*_a: object, **_kw: object):
        raise AssertionError("router.select_tools must not be called on fast-path hit")

    monkeypatch.setattr("beyond.agent.session.select_tools", fail_router)

    calls: list[tuple[str, dict]] = []

    def volume_control(action: str, level: int | None = None) -> str:
        calls.append(("volume_control", {"action": action, "level": level}))
        return f"volume:{action}:{level}"

    def system_power(action: str, confirm: bool = False) -> str:
        calls.append(("system_power", {"action": action, "confirm": confirm}))
        return "Workstation locked."

    def open_app(name: str) -> str:
        calls.append(("open_app", {"name": name}))
        return f"Opened {name}."

    mem = MemoryStore(db_path=tmp_path / "memory.db", embed_fn=lambda _t: [1.0, 0.0])
    try:
        speaker = _StubSpeaker()
        cfg = BeyondConfig(base_dir=tmp_path)
        tools = {
            "volume_control": volume_control,
            "system_power": system_power,
            "open_app": open_app,
        }
        brain = BeyondBrain(cfg, mem, speaker, tools, chat_fn=fail_chat)
        history: list[dict] = []

        assert brain.think(history, "mute") == "volume:mute:None"
        assert brain.think(history, "unmute") == "volume:unmute:None"
        assert brain.think(history, "volume up") == "volume:up:None"
        assert brain.think(history, "volume down") == "volume:down:None"
        assert brain.think(history, "set volume to 42") == "volume:set:42"
        assert brain.think(history, "lock my pc") == "Workstation locked."
        assert brain.think(history, "lock screen") == "Workstation locked."
        assert brain.think(history, "open notepad") == "Opened notepad."
        assert brain.think(history, "open calculator") == "Opened calculator."
        assert brain.think(history, "open chrome") == "Opened chrome."

        assert len(calls) == 10
        audit_rows = mem.recent_audit(limit=20)
        assert len(audit_rows) == 10
        assert all(row["decision"] == "fastpath" for row in audit_rows)
    finally:
        mem.close()


@pytest.mark.parametrize(
    "prompt",
    [
        "delete file secret.txt",
        "delete_file secret.txt",
        "close window notepad",
        "shutdown pc",
        "restart computer",
        "sleep my pc",
        "what time is it in Tokyo?",
        "open notepad and write a poem",
        "open the pod bay doors",
        "set volume to 150",
        "how are you doing today?",
    ],
)
def test_fastpath_never_matches_destructive_or_ambiguous_prompts(
    tmp_path: Path, prompt: str
) -> None:
    llm_calls: list[str] = []

    def fake_chat(**_kw: object):
        llm_calls.append(prompt)
        yield SimpleNamespace(message=SimpleNamespace(content="Handled by LLM."))

    def delete_file(path: str, confirm: bool = False) -> str:
        raise AssertionError("delete_file must not run on fastpath")

    def close_window(query: str, confirm: bool = False) -> str:
        raise AssertionError("close_window must not run on fastpath")

    def system_power(action: str, confirm: bool = False) -> str:
        raise AssertionError("destructive system_power must not run on fastpath")

    def open_app(name: str) -> str:
        return f"Opened {name}."

    def volume_control(action: str, level: int | None = None) -> str:
        return f"volume:{action}:{level}"

    mem = MemoryStore(db_path=tmp_path / "memory.db", embed_fn=lambda _t: [1.0, 0.0])
    try:
        speaker = _StubSpeaker()
        cfg = BeyondConfig(base_dir=tmp_path)
        tools = {
            "delete_file": delete_file,
            "close_window": close_window,
            "system_power": system_power,
            "open_app": open_app,
            "volume_control": volume_control,
        }
        brain = BeyondBrain(cfg, mem, speaker, tools, chat_fn=fake_chat)
        reply = brain.think([], prompt)

        assert reply == "Handled by LLM."
        assert llm_calls == [prompt]
        assert mem.recent_audit(limit=5) == []
    finally:
        mem.close()


def test_try_fastpath_formats_fixed_datetime_cleanly() -> None:
    fixed = datetime(2026, 12, 14, 9, 5)
    res_time = try_fastpath("What time is it?", {}, now=fixed)
    res_date = try_fastpath("What's the date?", {}, now=fixed)
    assert res_time is not None and res_time.reply == "It's 9:05 AM."
    assert res_date is not None and res_date.reply == "Today is Monday, December 14, 2026."
