"""Lightweight Agent-to-Agent (A2A) registry and delegation helper."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import threading
import urllib.error
import urllib.request
from typing import Any

from beyond.safety.redact import redact_text
from beyond.tools.web_reader import validate_public_url

__all__ = ["A2ARegistry", "AgentCard"]


@dataclass(frozen=True, slots=True)
class AgentCard:
    """Descriptor for a local or remote A2A-compatible specialist agent."""

    name: str
    description: str
    endpoint: str = ""
    capabilities: tuple[str, ...] = field(default_factory=tuple)


class A2ARegistry:
    """Thread-safe registry for delegating tasks to specialist agents."""

    def __init__(
        self,
        *,
        http_post_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._cards: dict[str, AgentCard] = {}
        self._handlers: dict[str, Callable[[str], str]] = {}
        self._http_post_fn = http_post_fn or self._default_post

    def register_local(
        self,
        name: str,
        *,
        description: str,
        handler: Callable[[str], str],
        capabilities: tuple[str, ...] = (),
    ) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("Agent name cannot be empty.")
        with self._lock:
            self._cards[key] = AgentCard(
                name=key, description=description, capabilities=capabilities
            )
            self._handlers[key] = handler

    def register_remote(
        self,
        name: str,
        *,
        description: str,
        endpoint: str,
        capabilities: tuple[str, ...] = (),
    ) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("Agent name cannot be empty.")
        validate_public_url(endpoint)
        with self._lock:
            self._cards[key] = AgentCard(
                name=key,
                description=description,
                endpoint=endpoint,
                capabilities=capabilities,
            )

    def list_agents(self) -> list[AgentCard]:
        with self._lock:
            return list(self._cards.values())

    def delegate(self, agent_name: str, task: str) -> str:
        key = agent_name.strip().lower()
        clean_task = redact_text(str(task).strip())
        if not clean_task:
            return "Task cannot be empty."
        with self._lock:
            card = self._cards.get(key)
            handler = self._handlers.get(key)
        if card is None:
            return f"Unknown agent: {agent_name}"
        if handler is not None:
            return redact_text(str(handler(clean_task) or ""))
        if not card.endpoint:
            return f"Agent {agent_name} has no handler or endpoint."
        validate_public_url(card.endpoint)
        data = self._http_post_fn(card.endpoint, {"task": clean_task})
        return redact_text(str(data.get("result") or data.get("reply") or ""))

    def _default_post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return dict(json.loads(resp.read().decode("utf-8")))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return {"result": f"A2A request failed: {exc}"}
