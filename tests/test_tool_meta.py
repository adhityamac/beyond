"""Unit tests for beyond.tools.meta (@tool metadata and ToolDispatcher)."""

from __future__ import annotations

import inspect
import time
from dataclasses import FrozenInstanceError

import pytest

from beyond.core.events import EventBus, ToolExecuted
from beyond.core.policy import PolicyDecision, TaintSource, decide
from beyond.core.types import ToolResult
from beyond.tools.meta import ToolDispatcher, ToolMeta, get_tool_meta, tool


def test_tool_meta_is_frozen_slotted_dataclass() -> None:
    meta = ToolMeta(name="read_note", tier=0, group="notes", timeout=5.0)
    assert meta.name == "read_note"
    assert meta.tier == 0
    assert meta.group == "notes"
    assert meta.timeout == 5.0
    assert not hasattr(meta, "__dict__")
    with pytest.raises(FrozenInstanceError):
        meta.tier = 1  # type: ignore[misc]


def test_tool_decorator_attaches_meta_and_preserves_signature() -> None:
    @tool(tier=1, group="files", timeout=3.5, name="custom_write")
    def write_item(path: str, content: str = "hi") -> str:
        """Write an item."""
        return f"{path}:{content}"

    meta = get_tool_meta(write_item)
    assert meta == ToolMeta(name="custom_write", tier=1, group="files", timeout=3.5)
    assert write_item.__name__ == "write_item"
    assert write_item.__doc__ == "Write an item."
    assert list(inspect.signature(write_item).parameters) == ["path", "content"]
    assert write_item("a.txt") == "a.txt:hi"


@pytest.mark.parametrize("bad_tier", [-1, 3, 99, True, False, "1"])
def test_tool_decorator_rejects_invalid_tier(bad_tier: object) -> None:
    with pytest.raises(ValueError, match="tier"):
        tool(tier=bad_tier, group="files")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_group", ["", "   ", None])
def test_tool_decorator_rejects_empty_group(bad_group: object) -> None:
    with pytest.raises(ValueError, match="group"):
        tool(tier=0, group=bad_group)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_timeout", [0, 0.0, -1.5, True, False])
def test_tool_decorator_rejects_invalid_timeout(bad_timeout: object) -> None:
    with pytest.raises(ValueError, match="timeout"):
        tool(tier=0, group="files", timeout=bad_timeout)  # type: ignore[arg-type]


def test_get_tool_meta_returns_none_for_undecorated() -> None:
    def plain_fn() -> str:
        return "ok"

    assert get_tool_meta(plain_fn) is None


def test_dispatcher_unknown_tool_emits_event() -> None:
    bus = EventBus()
    events: list[ToolExecuted] = []
    bus.subscribe(ToolExecuted, events.append)

    dispatcher = ToolDispatcher(tools={}, bus=bus)
    res = dispatcher.dispatch("missing_tool", {"x": 1})

    assert res.name == "missing_tool"
    assert res.ok is False
    assert "Unknown tool" in res.output
    assert len(events) == 1
    assert events[0].tool_name == "missing_tool"
    assert events[0].decision == "unknown"
    assert events[0].ok is False


def test_dispatcher_strips_llm_confirm_before_policy_and_execution() -> None:
    seen_policy_args: list[dict[str, object]] = []
    seen_fn_kwargs: list[dict[str, object]] = []

    @tool(tier=2, group="files")
    def delete_item(path: str, **kwargs: object) -> str:
        seen_fn_kwargs.append(dict(kwargs))
        return f"deleted {path}"

    def policy(
        name: str, args: dict[str, object], *, meta: ToolMeta | None, taint: object, confirmed: bool
    ) -> PolicyDecision:
        seen_policy_args.append(dict(args))
        return decide(
            name,
            tier=meta.tier if meta is not None else -1,
            group=meta.group if meta is not None else "",
            args=args,
            taint=taint,  # type: ignore[arg-type]
            confirmed=confirmed,
        )

    dispatcher = ToolDispatcher(tools={"delete_item": delete_item}, policy_fn=policy)

    blocked = dispatcher.dispatch(
        "delete_item",
        {"path": "a.txt", "confirm": True},
        confirmed=False,
    )
    assert blocked.ok is False
    assert blocked.output.startswith("CONFIRM_REQUIRED:")
    assert seen_policy_args == [{"path": "a.txt"}]
    assert seen_fn_kwargs == []

    allowed = dispatcher.dispatch(
        "delete_item",
        {"path": "a.txt", "confirm": True},
        confirmed=True,
    )
    assert allowed.ok is True
    assert allowed.output == "deleted a.txt"
    assert seen_fn_kwargs == [{}]


def test_dispatcher_default_tier2_confirmation_gate() -> None:
    @tool(tier=2, group="system")
    def wipe() -> str:
        return "wiped"

    bus = EventBus()
    events: list[ToolExecuted] = []
    bus.subscribe(ToolExecuted, events.append)
    dispatcher = ToolDispatcher(tools={"wipe": wipe}, bus=bus)

    res_unconfirmed = dispatcher.dispatch("wipe")
    assert res_unconfirmed.ok is False
    assert res_unconfirmed.output.startswith("CONFIRM_REQUIRED:")
    assert events[-1].decision == "confirm_required"
    assert events[-1].tier == "2"

    res_confirmed = dispatcher.dispatch("wipe", confirmed=True)
    assert res_confirmed.ok is True
    assert res_confirmed.output == "wiped"
    assert events[-1].decision == "allow"
    assert events[-1].ok is True


def test_dispatcher_policy_block_with_decision_object_and_taint() -> None:
    @tool(tier=1, group="net")
    def send_msg(body: str) -> str:
        return body

    captured_taint: list[object] = []

    def policy(
        name: str, args: dict[str, object], *, meta: ToolMeta | None, taint: object, confirmed: bool
    ) -> PolicyDecision:
        captured_taint.append(taint)
        if taint == "untrusted":
            return PolicyDecision(
                allowed=False,
                require_confirm=False,
                tier=meta.tier if meta else 1,
                reason="Blocked tainted call.",
                tainted=True,
            )
        return PolicyDecision(
            allowed=True,
            require_confirm=False,
            tier=meta.tier if meta else 1,
            reason="ok",
            tainted=False,
        )

    bus = EventBus()
    events: list[ToolExecuted] = []
    bus.subscribe(ToolExecuted, events.append)
    audit_log: list[dict[str, object]] = []

    dispatcher = ToolDispatcher(
        tools={"send_msg": send_msg},
        policy_fn=policy,
        audit_fn=audit_log.append,
        bus=bus,
    )
    res = dispatcher.dispatch("send_msg", {"body": "hi"}, taint="untrusted")

    assert res.ok is False
    assert res.output == "Blocked tainted call."
    assert captured_taint == ["untrusted"]
    assert len(events) == 1
    assert events[0].decision == "deny"
    assert events[0].ok is False
    assert len(audit_log) == 1
    assert audit_log[0]["decision"] == "deny"


def test_dispatcher_enforces_timeout() -> None:
    @tool(tier=0, group="test", timeout=0.05)
    def slow_tool() -> str:
        time.sleep(0.5)
        return "finished"

    bus = EventBus()
    events: list[ToolExecuted] = []
    bus.subscribe(ToolExecuted, events.append)
    dispatcher = ToolDispatcher(tools={"slow_tool": slow_tool}, bus=bus)

    started = time.monotonic()
    res = dispatcher.dispatch("slow_tool")
    elapsed = time.monotonic() - started

    assert res.ok is False
    assert "timed out" in res.output
    assert elapsed < 0.35
    assert len(events) == 1
    assert events[0].decision == "timeout"
    assert events[0].ok is False


def test_dispatcher_catches_tool_exception_and_preserves_tool_result() -> None:
    @tool(tier=0, group="test")
    def boom() -> str:
        raise RuntimeError("disk full")

    @tool(tier=0, group="test")
    def direct_result() -> ToolResult:
        return ToolResult(name="direct_result", output="raw", ok=True, untrusted=True)

    dispatcher = ToolDispatcher(tools={"boom": boom, "direct_result": direct_result})

    err = dispatcher.dispatch("boom")
    assert err.ok is False
    assert "disk full" in err.output

    direct = dispatcher.dispatch("direct_result")
    assert direct == ToolResult(name="direct_result", output="raw", ok=True, untrusted=True)


def test_dispatcher_default_policy_escalates_tainted_tier1_and_applies_arg_overrides() -> None:
    @tool(tier=1, group="files")
    def move_file(src: str, dst: str, overwrite: bool = False) -> str:
        return f"moved {src}->{dst} overwrite={overwrite}"

    @tool(tier=2, group="system")
    def system_power(action: str) -> str:
        return f"power:{action}"

    dispatcher = ToolDispatcher(tools={"move_file": move_file, "system_power": system_power})

    # Untainted move_file without overwrite is Tier 1 -> allowed
    ok_move = dispatcher.dispatch("move_file", {"src": "a", "dst": "b"})
    assert ok_move.ok is True

    # Tainted move_file escalates to confirm_required
    tainted_move = dispatcher.dispatch(
        "move_file", {"src": "a", "dst": "b"}, taint=TaintSource.WEB
    )
    assert tainted_move.ok is False
    assert tainted_move.output.startswith("CONFIRM_REQUIRED:")

    # Untainted move_file with overwrite=True overrides to Tier 2 -> confirm_required
    overwrite_move = dispatcher.dispatch(
        "move_file", {"src": "a", "dst": "b", "overwrite": True}
    )
    assert overwrite_move.ok is False
    assert overwrite_move.output.startswith("CONFIRM_REQUIRED:")

    # system_power(action="lock") overrides to Tier 1 -> allowed when untainted
    lock_res = dispatcher.dispatch("system_power", {"action": "lock"})
    assert lock_res.ok is True
    assert lock_res.output == "power:lock"

    # system_power(action="shutdown") remains Tier 2 -> confirm_required
    shutdown_res = dispatcher.dispatch("system_power", {"action": "shutdown"})
    assert shutdown_res.ok is False
    assert shutdown_res.output.startswith("CONFIRM_REQUIRED:")
