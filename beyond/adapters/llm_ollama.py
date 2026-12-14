"""Ollama streaming LLM adapter implementing ``beyond.ports.LLM``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import json
from typing import Any

import ollama

from beyond.core.types import LLMChunk, Message, ToolCall, ToolSpec


def _extract_chunk_fields(chunk: Any) -> tuple[str, list[Any]]:
    """Extract (content, tool_calls) from an Ollama stream chunk or mock."""
    msg = chunk.get("message") if isinstance(chunk, dict) else getattr(chunk, "message", None)
    if msg is None:
        return "", []
    if isinstance(msg, dict):
        content = msg.get("content") or ""
        tool_calls = list(msg.get("tool_calls") or [])
    else:
        content = getattr(msg, "content", None) or ""
        tool_calls = list(getattr(msg, "tool_calls", None) or [])
    return str(content), tool_calls


def _parse_tool_call(call: Any) -> tuple[str, dict[str, Any]]:
    """Normalize an Ollama tool call object or dict into (function_name, arguments_dict)."""
    if isinstance(call, dict):
        fn_obj = call.get("function") or {}
        name = str(fn_obj.get("name", ""))
        raw_args = fn_obj.get("arguments")
    else:
        fn_obj = getattr(call, "function", None)
        name = str(getattr(fn_obj, "name", "") if fn_obj is not None else "")
        raw_args = getattr(fn_obj, "arguments", None) if fn_obj is not None else None

    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            args = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            args = {}
    elif isinstance(raw_args, Mapping):
        args = dict(raw_args)
    else:
        args = {}
    return name, args


def _serialize_message(msg: Message) -> dict[str, Any]:
    """Convert a core ``Message`` into an Ollama chat message dict."""
    payload: dict[str, Any] = {"role": msg.role, "content": msg.content}
    if msg.tool_name:
        payload["tool_name"] = msg.tool_name
    if msg.tool_calls:
        payload["tool_calls"] = [
            {
                "function": {"name": tc.name, "arguments": tc.arguments},
                **({"id": tc.call_id} if tc.call_id else {}),
            }
            for tc in msg.tool_calls
        ]
    return payload


def _serialize_tool(tool: ToolSpec | Any) -> Any:
    """Convert a ``ToolSpec`` into an Ollama tool schema dict, passing callables through."""
    if isinstance(tool, ToolSpec):
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": {"type": "object", "properties": {}},
            },
        }
    return tool


def _extract_tool_call(raw_call: Any) -> ToolCall:
    """Normalize a raw Ollama tool call into a core ``ToolCall``."""
    name, args = _parse_tool_call(raw_call)
    call_id = (
        raw_call.get("id", "")
        if isinstance(raw_call, dict)
        else getattr(raw_call, "id", "")
    )
    return ToolCall(name=name, arguments=args, call_id=str(call_id or ""))


class OllamaLLMAdapter:
    """Thin ``beyond.ports.LLM`` adapter backed by ``ollama.chat``."""

    def __init__(
        self,
        model: str,
        num_ctx: int = 8192,
        keep_alive: str = "20m",
        chat_fn: Callable[..., Any] | None = None,
        temperature: float = 0.7,
    ) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.chat_fn = chat_fn or ollama.chat
        self.temperature = temperature

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        think: bool = False,
    ) -> Iterator[LLMChunk]:
        """Stream normalized ``LLMChunk`` items from Ollama."""
        kw: dict[str, Any] = {
            "model": self.model,
            "messages": [_serialize_message(m) for m in messages],
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
            },
            "think": think,
        }
        if tools:
            kw["tools"] = [_serialize_tool(t) for t in tools]

        try:
            raw_stream = self.chat_fn(**kw)
            for chunk in raw_stream:
                yield self._to_chunk(chunk)
        except ollama.ResponseError as exc:
            if "think" in str(exc).lower():
                kw.pop("think", None)
                for chunk in self.chat_fn(**kw):
                    yield self._to_chunk(chunk)
            else:
                raise

    @staticmethod
    def _to_chunk(raw_chunk: Any) -> LLMChunk:
        """Convert a raw Ollama stream chunk into ``LLMChunk``."""
        content, raw_calls = _extract_chunk_fields(raw_chunk)
        calls = tuple(_extract_tool_call(tc) for tc in raw_calls)
        done = bool(
            raw_chunk.get("done", False)
            if isinstance(raw_chunk, dict)
            else getattr(raw_chunk, "done", False)
        )
        return LLMChunk(content=content, tool_calls=calls, done=done)
