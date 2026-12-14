"""Tests for tool routing (<= 6 tools), code-enforced confirmation gate, and num_gpu=0."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from beyond.knowledge import KnowledgeBase
from beyond.memory import MemoryStore
from beyond.agent.router import select_tools
from beyond.safety import is_yes_confirmation, strip_llm_confirm


def test_select_tools_caps_at_six_and_routes_by_intent() -> None:
    names = [
        "open_app", "search_web", "find_file", "open_path",
        "create_folder", "move_file", "write_note", "delete_file",
        "clipboard_read", "clipboard_write", "system_status", "volume_control",
        "media_control", "brightness_control", "system_power", "fetch_webpage",
        "set_timer", "list_timers", "cancel_timer", "remember", "recall", "forget",
        "list_windows", "focus_window", "snap_window", "close_window",
        "get_active_window", "inspect_screen", "list_routines", "run_routine",
        "set_dnd", "watch_process", "briefing_now",
        "search_notes", "index_knowledge", "recall_conversations",
    ]
    tools = {n: (lambda n=n: n) for n in names}

    routed_screen = select_tools("what's on my screen right now?", tools)
    assert len(routed_screen) <= 6
    assert any(fn() == "inspect_screen" for fn in routed_screen)

    routed_win = select_tools("snap vscode left", tools)
    assert len(routed_win) <= 6
    assert any(fn() == "snap_window" for fn in routed_win)

    routed_timer = select_tools("set a timer for 5 minutes", tools)
    assert len(routed_timer) <= 6
    assert any(fn() == "set_timer" for fn in routed_timer)

    assert select_tools("what is 2 plus 2", tools) == []
    assert select_tools("how are you doing today?", tools) == []


def test_confirmation_helpers() -> None:
    assert is_yes_confirmation("Yes.") is True
    assert is_yes_confirmation("  confirm ") is True
    assert is_yes_confirmation("yeah") is False
    assert is_yes_confirmation("ok") is False
    assert is_yes_confirmation("no, stop") is False
    assert strip_llm_confirm({"path": "a.txt", "confirm": True}) == {"path": "a.txt"}


def test_brain_blocks_llm_confirm_true_and_requires_raw_user_yes(tmp_path: Path) -> None:
    from beyond.brain import BeyondBrain

    calls: list[dict] = []

    def delete_file(path: str, confirm: bool = False) -> str:
        """Delete a file."""
        calls.append({"path": path, "confirm": confirm})
        return f"Deleted {path}" if confirm else "CONFIRM_REQUIRED"

    class StubMem:
        def top_relevant(self, q, k=6):
            return []

    class StubSpeaker:
        def __init__(self):
            self.spoken = []

        def current_generation(self):
            return 1

        def is_interrupted(self, g):
            return False

        def say(self, text):
            self.spoken.append(text)

    turn_idx = 0

    def fake_chat(**kw):
        nonlocal turn_idx
        turn_idx += 1
        if turn_idx == 1:
            yield {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "delete_file",
                                "arguments": {"path": "secret.txt", "confirm": True},
                            }
                        }
                    ],
                }
            }
        else:
            yield {"message": {"content": "Delete secret.txt? Say yes to confirm.", "tool_calls": []}}

    cfg = SimpleNamespace(name="Beyond", model="m", num_ctx=8192, keep_alive="5m", max_history=10, top_k_memories=4)
    speaker = StubSpeaker()
    brain = BeyondBrain(cfg, StubMem(), speaker, {"delete_file": delete_file}, chat_fn=fake_chat)

    history: list[dict] = []
    brain.think(history, "delete secret.txt")
    # LLM passed confirm=True, but Python blocked execution!
    assert calls == []

    # User says "no" -> cancelled, still not executed
    brain.think(history, "no")
    assert calls == []
    assert speaker.spoken[-1] == "Cancelled."

    # Trigger again and user says "yes" -> code executes with confirm=True
    turn_idx = 0
    brain.think(history, "delete secret.txt")
    assert calls == []
    brain.think(history, "yes")
    assert calls == [{"path": "secret.txt", "confirm": True}]


def test_embedders_pass_num_gpu_zero(tmp_path: Path) -> None:
    fake_resp = SimpleNamespace(embeddings=[[1.0, 0.0, 0.0]])
    with patch("beyond.memory.ollama.embed", return_value=fake_resp) as m_mem:
        mem = MemoryStore(tmp_path / "m.db")
        mem.remember("User likes black coffee")
        mem.close()
        assert m_mem.call_args.kwargs.get("options") == {"num_gpu": 0}

    with patch("beyond.knowledge.ollama.embed", return_value=fake_resp) as m_kb:
        kb = KnowledgeBase(tmp_path / "k.db")
        kb.save_session_summary("Discussed phase 1")
        kb.close()
        assert m_kb.call_args.kwargs.get("options") == {"num_gpu": 0}
