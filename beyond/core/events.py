"""Core event dataclasses and a lightweight synchronous EventBus."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
import time
from typing import Any


@dataclass(frozen=True, slots=True)
class StateChanged:
    """Emitted when the assistant voice state machine transitions."""

    previous: str
    current: str
    ts: float = field(default_factory=time.time)


@dataclass(frozen=True, slots=True)
class ToolExecuted:
    """Emitted after a tool call is evaluated and executed."""

    tool_name: str
    tier: str
    decision: str
    ok: bool
    ts: float = field(default_factory=time.time)


@dataclass(frozen=True, slots=True)
class TurnCompleted:
    """Emitted when a user turn finishes."""

    user_text: str
    reply_text: str
    tools_n: int = 0
    total_ms: int = 0
    ts: float = field(default_factory=time.time)


@dataclass(frozen=True, slots=True)
class TurnToken:
    """Emitted for streaming user/assistant text tokens."""

    text: str
    role: str = "assistant"
    done: bool = False
    ts: float = field(default_factory=time.time)


@dataclass(frozen=True, slots=True)
class ConfirmationRequested:
    """Emitted when a tool call requires explicit user confirmation."""

    tool_name: str
    args_summary: str
    timeout_s: float = 20.0
    ts: float = field(default_factory=time.time)


@dataclass(frozen=True, slots=True)
class ConfirmationResolved:
    """Emitted when a pending confirmation is approved or denied."""

    tool_name: str
    approved: bool
    ts: float = field(default_factory=time.time)


class EventBus:
    """Simple in-process publish/subscribe bus for core events."""

    def __init__(self) -> None:
        self._subscribers: dict[type[Any], list[Callable[[Any], None]]] = defaultdict(list)

    def subscribe(self, event_type: type[Any], handler: Callable[[Any], None]) -> None:
        """Register ``handler`` for events of ``event_type``."""
        self._subscribers[event_type].append(handler)

    def publish(self, event: Any) -> None:
        """Deliver ``event`` to subscribers registered for its exact type."""
        for handler in list(self._subscribers.get(type(event), ())):
            handler(event)
