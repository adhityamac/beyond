"""Plan -> Act -> Observe -> Verify agent execution loop."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from beyond.core.events import EventBus, TurnCompleted
from beyond.core.policy import TaintSource
from beyond.core.types import Message, ToolCall, ToolResult, ToolSpec
from beyond.tools.meta import ToolDispatcher, ToolMeta, get_tool_meta

__all__ = ["AgentLoop", "TurnResult"]

_DEFAULT_MAX_ROUNDS = 10


@dataclass(frozen=True, slots=True)
class TurnResult:
    """Immutable outcome of a single :class:`AgentLoop` turn."""

    text: str
    tool_results: tuple[ToolResult, ...]
    rounds: int
    tainted: bool
    aborted_reason: str | None = None


def _parse_tool_call(raw: Any) -> ToolCall:
    """Normalize a raw dict, object, or ToolCall into a :class:`ToolCall`."""
    if isinstance(raw, ToolCall):
        return raw
    if isinstance(raw, Mapping):
        fn = raw.get("function") if isinstance(raw.get("function"), Mapping) else raw
        name = str(fn.get("name", ""))
        args = fn.get("arguments", fn.get("args", {}))
        call_id = str(raw.get("id", raw.get("call_id", "")) or "")
    else:
        fn = getattr(raw, "function", raw)
        name = str(getattr(fn, "name", "") or "")
        args = getattr(fn, "arguments", getattr(fn, "args", {}))
        call_id = str(getattr(raw, "id", getattr(raw, "call_id", "")) or "")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    return ToolCall(name=name, arguments=dict(args) if isinstance(args, Mapping) else {}, call_id=call_id)


def _parse_llm_response(raw: Any) -> tuple[str, tuple[ToolCall, ...]]:
    """Extract ``(text, tool_calls)`` from an LLM response or chunk stream."""
    if raw is None:
        return "", ()
    if isinstance(raw, str):
        return raw, ()
    if isinstance(raw, Mapping):
        msg = raw.get("message") if isinstance(raw.get("message"), Mapping) else raw
        text = str(msg.get("content", msg.get("text", "")) or "")
        return text, tuple(_parse_tool_call(tc) for tc in (msg.get("tool_calls") or ()))
    msg = getattr(raw, "message", None)
    if msg is not None:
        return _parse_llm_response(msg)
    if any(hasattr(raw, attr) for attr in ("content", "text", "tool_calls")):
        text = str(getattr(raw, "content", getattr(raw, "text", "")) or "")
        return text, tuple(_parse_tool_call(tc) for tc in (getattr(raw, "tool_calls", None) or ()))
    parts: list[str] = []
    calls: list[ToolCall] = []
    for chunk in raw:
        chunk_text, chunk_calls = _parse_llm_response(chunk)
        if chunk_text:
            parts.append(chunk_text)
        calls.extend(chunk_calls)
    return "".join(parts), tuple(calls)


def _interpret_guard_verdict(verdict: Any, default_reason: str) -> tuple[bool, str]:
    """Normalize a duck-typed guard verdict into ``(allowed, reason)``."""
    if verdict is None or verdict is True:
        return True, ""
    if verdict is False:
        return False, default_reason
    if isinstance(verdict, str):
        return (True, "") if verdict.strip().lower() in ("", "allow", "ok") else (False, verdict)
    if isinstance(verdict, tuple) and len(verdict) >= 1:
        allowed = bool(verdict[0])
        reason = str(verdict[1]) if len(verdict) > 1 and verdict[1] else default_reason
        return allowed, "" if allowed else reason
    for attr in ("allowed", "ok"):
        if hasattr(verdict, attr):
            allowed = bool(getattr(verdict, attr))
            reason = str(getattr(verdict, "reason", "") or default_reason)
            return allowed, "" if allowed else reason
    return bool(verdict), "" if verdict else default_reason


def _last_user_text(messages: Sequence[Mapping[str, Any]]) -> str:
    """Return the most recent user message content, or ``""``."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return str(msg.get("content", "") or "")
    return ""


def _tool_meta_map(tools: Sequence[Callable[..., Any]], dispatcher: ToolDispatcher) -> dict[str, ToolMeta]:
    """Build a mapping from tool name to :class:`ToolMeta`."""
    metas: dict[str, ToolMeta] = {}
    registered = getattr(dispatcher, "_tools", None)
    if isinstance(registered, Mapping):
        for name, fn in registered.items():
            if (meta := get_tool_meta(fn)) is not None:
                metas[str(name)] = meta
    for fn in tools:
        if (meta := get_tool_meta(fn)) is not None:
            metas[meta.name] = meta
    return metas


class AgentLoop:
    """Bounded Plan -> Act -> Observe -> Verify loop over an LLM and ToolDispatcher."""

    def __init__(
        self,
        llm: Any,
        dispatcher: ToolDispatcher,
        guard: Any = None,
        bus: EventBus | None = None,
        *,
        max_rounds: int = _DEFAULT_MAX_ROUNDS,
    ) -> None:
        self._llm = llm
        self._dispatcher = dispatcher
        self._guard = guard
        self._bus = bus
        self._max_rounds = max(1, int(max_rounds))

    def _call_llm(self, history: list[dict[str, Any]], tools: Sequence[Callable[..., Any]]) -> tuple[str, tuple[ToolCall, ...]]:
        """Invoke the configured LLM using ``.chat``, callable, or ``.stream``."""
        tool_list = list(tools)
        chat_fn = getattr(self._llm, "chat", None)
        if callable(chat_fn):
            return _parse_llm_response(chat_fn(history, tools=tool_list))
        if callable(self._llm):
            return _parse_llm_response(self._llm(history, tools=tool_list))
        stream_fn = getattr(self._llm, "stream", None)
        if callable(stream_fn):
            core_msgs = [
                Message(role=str(m.get("role", "")), content=str(m.get("content", "")), tool_name=str(m.get("tool_name", "")))
                for m in history
            ]
            specs = [
                ToolSpec(
                    name=meta.name if (meta := get_tool_meta(fn)) else getattr(fn, "__name__", "tool"),
                    description=getattr(fn, "__doc__", "") or "",
                    tier=str(meta.tier) if meta else "0",
                    group=meta.group if meta else "general",
                    timeout_s=meta.timeout if meta else 10.0,
                )
                for fn in tool_list
            ]
            return _parse_llm_response(stream_fn(core_msgs, tools=specs or None))
        raise TypeError("llm must be callable or provide .chat() / .stream()")

    def _update_taint(self, current: TaintSource, meta: ToolMeta | None, result: ToolResult) -> TaintSource:
        """Escalate turn taint when an executed tool is untrusted or in web/mcp."""
        if not result.ok and not result.untrusted:
            return current
        if meta is not None:
            if meta.group == "mcp":
                return TaintSource.MCP
            if meta.group == "web":
                return TaintSource.WEB
        if result.untrusted and current == TaintSource.NONE:
            return TaintSource.WEB
        return current

    def _finish(
        self,
        *,
        user_text: str,
        text: str,
        tool_results: list[ToolResult],
        rounds: int,
        taint: TaintSource,
        started: float,
        aborted_reason: str | None = None,
    ) -> TurnResult:
        """Build :class:`TurnResult` and publish :class:`TurnCompleted`."""
        result = TurnResult(
            text=text,
            tool_results=tuple(tool_results),
            rounds=rounds,
            tainted=taint != TaintSource.NONE,
            aborted_reason=aborted_reason,
        )
        if self._bus is not None:
            self._bus.publish(
                TurnCompleted(
                    user_text=user_text,
                    reply_text=result.text,
                    tools_n=len(tool_results),
                    total_ms=int((time.monotonic() - started) * 1000),
                )
            )
        return result

    def run_turn(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[Callable[..., Any]] = (),
        *,
        confirmed: bool = False,
    ) -> TurnResult:
        """Execute a single user turn through Plan -> Act -> Observe -> Verify."""
        started = time.monotonic()
        history = [dict(m) for m in messages]
        user_text = _last_user_text(history)
        meta_map = _tool_meta_map(tools, self._dispatcher)
        tool_results: list[ToolResult] = []
        taint = TaintSource.NONE
        rounds = 0

        if self._guard is not None and hasattr(self._guard, "begin_turn"):
            self._guard.begin_turn()

        for round_idx in range(self._max_rounds):
            # Plan: verify round budget before querying the model.
            if self._guard is not None and hasattr(self._guard, "check_round"):
                allowed, reason = _interpret_guard_verdict(
                    self._guard.check_round(round_idx), f"Guard aborted at round {round_idx}."
                )
                if not allowed:
                    return self._finish(
                        user_text=user_text, text=reason, tool_results=tool_results,
                        rounds=rounds, taint=taint, started=started, aborted_reason=reason,
                    )

            rounds += 1
            text, tool_calls = self._call_llm(history, tools)
            if not tool_calls:
                return self._finish(
                    user_text=user_text, text=text, tool_results=tool_results,
                    rounds=rounds, taint=taint, started=started,
                )

            history.append({
                "role": "assistant",
                "content": text,
                "tool_calls": [{"name": tc.name, "arguments": dict(tc.arguments)} for tc in tool_calls],
            })

            # Act -> Observe -> Verify for each requested tool call.
            for tc in tool_calls:
                if self._guard is not None and hasattr(self._guard, "check_tool_call"):
                    allowed, reason = _interpret_guard_verdict(
                        self._guard.check_tool_call(tc.name, tc.arguments),
                        f"Guard blocked tool call '{tc.name}'.",
                    )
                    if not allowed:
                        return self._finish(
                            user_text=user_text, text=reason, tool_results=tool_results,
                            rounds=rounds, taint=taint, started=started, aborted_reason=reason,
                        )

                result = self._dispatcher.dispatch(tc.name, tc.arguments, taint=taint, confirmed=confirmed)
                tool_results.append(result)
                taint = self._update_taint(taint, meta_map.get(tc.name), result)

                if not result.ok and result.output.startswith("CONFIRM_REQUIRED:"):
                    return self._finish(
                        user_text=user_text, text=result.output, tool_results=tool_results,
                        rounds=rounds, taint=taint, started=started, aborted_reason="confirm_required",
                    )

                history.append({"role": "tool", "tool_name": tc.name, "content": result.output})

        return self._finish(
            user_text=user_text,
            text=f"Aborted after reaching max rounds ({self._max_rounds}).",
            tool_results=tool_results,
            rounds=rounds,
            taint=taint,
            started=started,
            aborted_reason="max_rounds",
        )
