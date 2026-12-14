"""Internal parsing and normalization helpers for :mod:`beyond.agent.loop`."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from beyond.core.policy import TaintSource, decide
from beyond.core.types import Message, ToolCall
from beyond.safety import ActionTier, classify_tool_tier
from beyond.tools.meta import ToolDispatcher, ToolMeta, get_tool_meta


def parse_tool_call(raw: Any) -> ToolCall:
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


def parse_llm_response(raw: Any) -> tuple[str, tuple[ToolCall, ...]]:
    """Extract ``(text, tool_calls)`` from an LLM response or chunk stream."""
    if raw is None:
        return "", ()
    if isinstance(raw, str):
        return raw, ()
    if isinstance(raw, Mapping):
        msg = raw.get("message") if isinstance(raw.get("message"), Mapping) else raw
        text = str(msg.get("content", msg.get("text", "")) or "")
        return text, tuple(parse_tool_call(tc) for tc in (msg.get("tool_calls") or ()))
    msg = getattr(raw, "message", None)
    if msg is not None:
        return parse_llm_response(msg)
    if any(hasattr(raw, attr) for attr in ("content", "text", "tool_calls")):
        text = str(getattr(raw, "content", getattr(raw, "text", "")) or "")
        return text, tuple(parse_tool_call(tc) for tc in (getattr(raw, "tool_calls", None) or ()))
    parts: list[str] = []
    calls: list[ToolCall] = []
    for chunk in raw:
        chunk_text, chunk_calls = parse_llm_response(chunk)
        if chunk_text:
            parts.append(chunk_text)
        calls.extend(chunk_calls)
    return "".join(parts), tuple(calls)


def interpret_guard_verdict(verdict: Any, default_reason: str) -> tuple[bool, str]:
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


def last_user_text(messages: Sequence[Mapping[str, Any]]) -> str:
    """Return the most recent user message content, or ``""``."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return str(msg.get("content", "") or "")
    return ""


def tool_meta_map(tools: Sequence[Callable[..., Any]], dispatcher: ToolDispatcher) -> dict[str, ToolMeta]:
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


def to_core_messages(history: Sequence[Mapping[str, Any]]) -> list[Message]:
    """Convert dict-based chat history to core :class:`Message` objects."""
    return [
        Message(
            role=str(m.get("role", "")),
            content=str(m.get("content", "")),
            tool_calls=tuple(parse_tool_call(tc) for tc in (m.get("tool_calls") or ())),
            tool_name=str(m.get("tool_name", "")),
        )
        for m in history
    ]


def session_policy_bridge(
    tool_name: str,
    args: dict[str, Any],
    *,
    meta: ToolMeta | None,
    taint: Any,
    confirmed: bool,
) -> Any:
    """Bridge ToolDispatcher policy checks to ``beyond.core.policy.decide``."""
    if meta is not None:
        tier, group = meta.tier, meta.group
    else:
        tier = 2 if classify_tool_tier(tool_name, args) == ActionTier.CONFIRM_REQUIRED else 0
        group = "general"
    return decide(
        tool_name,
        tier=tier,
        group=group,
        args=args,
        taint=taint if taint is not None else TaintSource.NONE,
        confirmed=confirmed,
    )
