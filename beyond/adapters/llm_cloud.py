"""Hybrid cloud-to-local LLM adapter with secret redaction and Ollama fallback."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any

from beyond.core.types import LLMChunk, Message, ToolCall, ToolSpec
from beyond.safety.redact import redact_text

__all__ = ["HybridLLMAdapter"]

logger = logging.getLogger(__name__)


def _serialize_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = getattr(msg, "role", "user")
        content = redact_text(str(getattr(msg, "content", "") or ""))
        out.append({"role": role, "content": content})
    return out


def _serialize_openai_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    serialized: list[dict[str, Any]] = []
    for t in tools:
        if isinstance(t, ToolSpec):
            serialized.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters or {"type": "object", "properties": {}},
                    },
                }
            )
        elif isinstance(t, dict):
            serialized.append(t)
    return serialized or None


def _parse_openai_response(data: dict[str, Any]) -> LLMChunk:
    choices = data.get("choices") or []
    if not choices:
        return LLMChunk(content="", done=True)
    msg = (choices[0] or {}).get("message") or {}
    content = str(msg.get("content") or "")
    raw_calls = msg.get("tool_calls") or []
    calls: list[ToolCall] = []
    for raw in raw_calls:
        fn = (raw or {}).get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        calls.append(ToolCall(name=name, arguments=args, call_id=str(raw.get("id") or "")))
    return LLMChunk(content=content, tool_calls=tuple(calls), done=True)


class HybridLLMAdapter:
    """Routes turns to an OpenAI-compatible cloud endpoint and falls back to local LLM."""

    def __init__(
        self,
        local_llm: Any,
        *,
        cloud_url: str | None = None,
        cloud_model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 20.0,
        post_fn: Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]] | None = None,
    ) -> None:
        self.local_llm = local_llm
        self.cloud_url = (
            cloud_url if cloud_url is not None else os.environ.get("BEYOND_CLOUD_URL", "")
        ).strip().rstrip("/")
        self.cloud_model = (
            cloud_model
            if cloud_model is not None
            else os.environ.get("BEYOND_CLOUD_MODEL", "")
        ).strip()
        self.api_key = (
            api_key if api_key is not None else os.environ.get("BEYOND_CLOUD_API_KEY", "")
        ).strip()
        self.timeout_s = float(timeout_s)
        self._post_fn = post_fn or self._default_post

    @property
    def cloud_configured(self) -> bool:
        """Return True when a cloud endpoint URL and model are configured."""
        return bool(self.cloud_url and self.cloud_model)

    def _default_post(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        think: bool = False,
    ) -> Iterator[LLMChunk]:
        """Try cloud completion first (with secret redaction); fall back to ``local_llm``."""
        if self.cloud_configured:
            endpoint = (
                self.cloud_url
                if self.cloud_url.endswith("/chat/completions")
                else f"{self.cloud_url}/chat/completions"
            )
            payload: dict[str, Any] = {
                "model": self.cloud_model,
                "messages": _serialize_openai_messages(messages),
                "stream": False,
            }
            tool_defs = _serialize_openai_tools(tools)
            if tool_defs:
                payload["tools"] = tool_defs
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            try:
                data = self._post_fn(endpoint, payload, headers)
                yield _parse_openai_response(data)
                return
            except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
                logger.warning("Cloud LLM failed (%s); falling back to local Ollama.", exc)

        yield from self.local_llm.stream(messages, tools=tools, think=think)
