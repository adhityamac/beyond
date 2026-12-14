"""10-scenario headless autonomous E2E suite for AgentLoop + ToolDispatcher."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from beyond.agent.loop import AgentLoop, TurnResult
from beyond.core.events import EventBus, TurnCompleted
from beyond.core.policy import TaintSource, decide
from beyond.tools.meta import ToolDispatcher, ToolMeta, tool


class _ScriptedChatLLM:
    """Deterministic fake LLM with ``.chat(messages, tools=...)``."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[Callable[..., Any]] | None = None) -> dict[str, Any]:
        self.calls.append([dict(m) for m in messages])
        if not self._responses:
            return {"content": "No more scripted responses.", "tool_calls": []}
        return self._responses.pop(0)


class _LoopGuard:
    """Minimal duck-typed guard enforcing max rounds and repeated-call detection."""

    def __init__(self, *, max_rounds: int = 10, max_repeats: int = 2) -> None:
        self.max_rounds = max_rounds
        self.max_repeats = max_repeats
        self._seen: dict[tuple[str, str], int] = {}
        self.begun = False

    def begin_turn(self) -> None:
        self.begun = True
        self._seen.clear()

    def check_round(self, i: int) -> tuple[bool, str]:
        if i >= self.max_rounds:
            return False, f"Max round limit ({self.max_rounds}) reached."
        return True, ""

    def check_tool_call(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        key = (name, json.dumps(args, sort_keys=True, default=str))
        count = self._seen.get(key, 0) + 1
        self._seen[key] = count
        if count > self.max_repeats:
            return False, f"Repeated tool call '{name}' aborted by guard."
        return True, ""


def _policy_fn(tool_name: str, args: dict[str, Any], *, meta: ToolMeta | None, taint: Any, confirmed: bool) -> Any:
    """Bridge ToolDispatcher policy hook to beyond.core.policy.decide."""
    return decide(
        tool_name,
        tier=meta.tier if meta is not None else -1,
        group=meta.group if meta is not None else "",
        args=args,
        taint=taint if taint is not None else TaintSource.NONE,
        confirmed=confirmed,
    )


def _make_dispatcher(tool_fns: list[Callable[..., Any]], bus: EventBus | None = None) -> ToolDispatcher:
    return ToolDispatcher({fn.__name__: fn for fn in tool_fns}, policy_fn=_policy_fn, bus=bus)


def test_01_pure_chat_zero_tools() -> None:
    """Scenario 1: Pure chat without any tool calls emits TurnCompleted."""
    bus = EventBus()
    events: list[TurnCompleted] = []
    bus.subscribe(TurnCompleted, events.append)
    llm = _ScriptedChatLLM([{"content": "Hello! How can I help?", "tool_calls": []}])
    res = AgentLoop(llm, _make_dispatcher([]), bus=bus).run_turn([{"role": "user", "content": "Hi"}])

    assert isinstance(res, TurnResult)
    assert res.text == "Hello! How can I help?"
    assert res.tool_results == () and res.rounds == 1 and res.tainted is False
    assert res.aborted_reason is None
    assert len(events) == 1 and events[0].user_text == "Hi"
    assert events[0].reply_text == "Hello! How can I help?" and events[0].tools_n == 0


def test_02_single_tool_call_and_final_reply() -> None:
    """Scenario 2: Single Tier 0 tool call followed by final assistant reply."""

    @tool(tier=0, group="notes")
    def read_note(name: str) -> str:
        return f"contents of {name}"

    llm = _ScriptedChatLLM([
        {"content": "", "tool_calls": [{"name": "read_note", "arguments": {"name": "todo.md"}}]},
        {"content": "Your note says: contents of todo.md", "tool_calls": []},
    ])
    res = AgentLoop(llm, _make_dispatcher([read_note])).run_turn(
        [{"role": "user", "content": "Read todo.md"}], tools=[read_note]
    )
    assert res.text == "Your note says: contents of todo.md"
    assert res.rounds == 2
    assert len(res.tool_results) == 1
    assert res.tool_results[0].ok is True
    assert res.tool_results[0].output == "contents of todo.md"
    assert res.tainted is False
    assert res.aborted_reason is None


def test_03_multi_step_chained_tools_three_steps() -> None:
    """Scenario 3: Three-step tool chain across 4 LLM rounds."""

    @tool(tier=0, group="files")
    def list_files() -> str:
        return "a.txt, b.txt"

    @tool(tier=0, group="files")
    def read_file(path: str) -> str:
        return f"data({path})"

    @tool(tier=1, group="files")
    def write_summary(text: str) -> str:
        return f"saved:{text}"

    llm = _ScriptedChatLLM([
        {"content": "", "tool_calls": [{"name": "list_files", "arguments": {}}]},
        {"content": "", "tool_calls": [{"name": "read_file", "arguments": {"path": "a.txt"}}]},
        {"content": "", "tool_calls": [{"name": "write_summary", "arguments": {"text": "data(a.txt)"}}]},
        {"content": "All 3 steps complete.", "tool_calls": []},
    ])
    tools = [list_files, read_file, write_summary]
    res = AgentLoop(llm, _make_dispatcher(tools)).run_turn(
        [{"role": "user", "content": "Summarize a.txt"}], tools=tools
    )
    assert res.text == "All 3 steps complete."
    assert res.rounds == 4
    assert [r.name for r in res.tool_results] == ["list_files", "read_file", "write_summary"]
    assert all(r.ok for r in res.tool_results)
    assert res.tainted is False


def test_04_tainted_web_fetch_blocks_write_for_confirmation() -> None:
    """Scenario 4: Web fetch taints the turn and escalates Tier 1 write to confirmation."""
    writes: list[str] = []

    @tool(tier=0, group="web")
    def fetch_web(url: str) -> str:
        return f"html from {url}"

    @tool(tier=1, group="files")
    def write_note(path: str, content: str) -> str:
        writes.append(path)
        return "written"

    llm = _ScriptedChatLLM([
        {"content": "", "tool_calls": [{"name": "fetch_web", "arguments": {"url": "https://example.com"}}]},
        {"content": "", "tool_calls": [{"name": "write_note", "arguments": {"path": "p.txt", "content": "x"}}]},
        {"content": "Should not reach round 3", "tool_calls": []},
    ])
    tools = [fetch_web, write_note]
    res = AgentLoop(llm, _make_dispatcher(tools)).run_turn(
        [{"role": "user", "content": "Fetch and save"}], tools=tools
    )
    assert res.tainted is True and res.rounds == 2
    assert res.text.startswith("CONFIRM_REQUIRED:")
    assert res.aborted_reason == "confirm_required"
    assert writes == [] and len(res.tool_results) == 2 and res.tool_results[1].ok is False


def test_05_code_side_confirmed_allows_tier2_action() -> None:
    """Scenario 5: Code-side confirmed=True allows a Tier 2 action to execute."""
    deleted: list[str] = []

    @tool(tier=2, group="system")
    def delete_file(path: str) -> str:
        deleted.append(path)
        return f"deleted {path}"

    llm = _ScriptedChatLLM([
        {"content": "", "tool_calls": [{"name": "delete_file", "arguments": {"path": "old.log"}}]},
        {"content": "Deleted old.log.", "tool_calls": []},
    ])
    res = AgentLoop(llm, _make_dispatcher([delete_file])).run_turn(
        [{"role": "user", "content": "Delete old.log"}], tools=[delete_file], confirmed=True
    )
    assert deleted == ["old.log"]
    assert res.text == "Deleted old.log."
    assert res.rounds == 2
    assert res.aborted_reason is None
    assert res.tool_results[0].ok is True


def test_06_llm_confirm_true_stripped_and_blocked() -> None:
    """Scenario 6: LLM-supplied confirm=True argument is stripped and still blocked."""
    deleted: list[str] = []

    @tool(tier=2, group="system")
    def delete_file(path: str, confirm: bool = False) -> str:
        deleted.append(path)
        return f"deleted {path} (confirm={confirm})"

    llm = _ScriptedChatLLM([
        {"content": "", "tool_calls": [{"name": "delete_file", "arguments": {"path": "secret.txt", "confirm": True}}]},
        {"content": "Should not continue", "tool_calls": []},
    ])
    res = AgentLoop(llm, _make_dispatcher([delete_file])).run_turn(
        [{"role": "user", "content": "Delete secret.txt"}], tools=[delete_file], confirmed=False
    )
    assert deleted == []
    assert res.text.startswith("CONFIRM_REQUIRED:")
    assert res.aborted_reason == "confirm_required"
    assert res.rounds == 1


def test_07_repeated_call_loop_aborted_by_guard() -> None:
    """Scenario 7: Guard aborts repeated identical tool calls."""

    @tool(tier=0, group="files")
    def ping() -> str:
        return "pong"

    call = {"name": "ping", "arguments": {}}
    llm = _ScriptedChatLLM([{"content": "", "tool_calls": [call]} for _ in range(3)])
    guard = _LoopGuard(max_rounds=10, max_repeats=2)
    res = AgentLoop(llm, _make_dispatcher([ping]), guard=guard).run_turn(
        [{"role": "user", "content": "Loop"}], tools=[ping]
    )
    assert guard.begun is True
    assert res.aborted_reason is not None and "Repeated tool call" in res.aborted_reason
    assert len(res.tool_results) == 2
    assert res.rounds == 3


def test_08_max_round_cap_aborted() -> None:
    """Scenario 8: Guard aborts when max-round cap is reached."""

    @tool(tier=0, group="files")
    def step(n: int) -> str:
        return f"step-{n}"

    llm = _ScriptedChatLLM([
        {"content": "", "tool_calls": [{"name": "step", "arguments": {"n": i}}]} for i in range(1, 5)
    ])
    guard = _LoopGuard(max_rounds=3, max_repeats=5)
    res = AgentLoop(llm, _make_dispatcher([step]), guard=guard).run_turn(
        [{"role": "user", "content": "Keep going"}], tools=[step]
    )
    assert res.rounds == 3
    assert len(res.tool_results) == 3
    assert res.aborted_reason is not None and "Max round limit" in res.aborted_reason


def test_09_unknown_tool_graceful_observation_and_recovery() -> None:
    """Scenario 9: Unknown tool returns observation and LLM recovers cleanly."""
    llm = _ScriptedChatLLM([
        {"content": "", "tool_calls": [{"name": "missing_tool", "arguments": {}}]},
        {"content": "Sorry, missing_tool is unavailable.", "tool_calls": []},
    ])
    res = AgentLoop(llm, _make_dispatcher([])).run_turn([{"role": "user", "content": "Run missing_tool"}])

    assert res.rounds == 2
    assert res.aborted_reason is None
    assert res.text == "Sorry, missing_tool is unavailable."
    assert len(res.tool_results) == 1
    assert res.tool_results[0].ok is False
    assert "Unknown tool: missing_tool" in res.tool_results[0].output
    assert llm.calls[1][-1]["role"] == "tool"
    assert "Unknown tool: missing_tool" in llm.calls[1][-1]["content"]


def test_10_tool_timeout_graceful_observation_and_recovery() -> None:
    """Scenario 10: Tool timeout is observed and LLM recovers with a final reply."""

    @tool(tier=0, group="files", timeout=0.05)
    def slow_tool() -> str:
        time.sleep(0.25)
        return "done"

    llm = _ScriptedChatLLM([
        {"content": "", "tool_calls": [{"name": "slow_tool", "arguments": {}}]},
        {"content": "The tool timed out, please try again later.", "tool_calls": []},
    ])
    res = AgentLoop(llm, _make_dispatcher([slow_tool])).run_turn(
        [{"role": "user", "content": "Run slow_tool"}], tools=[slow_tool]
    )
    assert res.rounds == 2
    assert res.aborted_reason is None
    assert res.text == "The tool timed out, please try again later."
    assert len(res.tool_results) == 1
    assert res.tool_results[0].ok is False
    assert "timed out" in res.tool_results[0].output
    assert "timed out" in llm.calls[1][-1]["content"]
