"""Frozen core domain dataclasses for Beyond (zero external dependencies)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Normalized LLM tool invocation request."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Outcome of executing a single tool."""

    name: str
    output: str
    ok: bool = True
    untrusted: bool = False
    undo_token: str = ""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Metadata describing a registered tool."""

    name: str
    description: str
    tier: str
    group: str
    timeout_s: float = 15.0
    undo: bool = False
    online: bool = False


@dataclass(frozen=True, slots=True)
class Message:
    """Single conversation message."""

    role: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_name: str = ""


@dataclass(frozen=True, slots=True)
class LLMChunk:
    """Single streamed chunk from an LLM port."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    done: bool = False


@dataclass(frozen=True, slots=True)
class Audio:
    """Decoded mono PCM audio buffer."""

    samples: Any
    sample_rate: int


@dataclass(frozen=True, slots=True)
class Plan:
    """Bounded multi-step execution plan."""

    goal: str
    steps: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Turn:
    """Completed assistant turn summary."""

    user_text: str
    reply_text: str
    tool_results: tuple[ToolResult, ...] = ()
    tainted: bool = False
