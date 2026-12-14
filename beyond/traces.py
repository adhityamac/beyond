"""Structured turn trace recorder for debugging and evals."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import threading
import time
from typing import Any

from beyond.safety.redact import redact_text

__all__ = ["TraceStore", "TurnTrace"]


@dataclass(frozen=True, slots=True)
class TurnTrace:
    """Immutable record of a single Beyond turn execution."""

    turn_id: int
    timestamp: float
    user_text: str
    reply: str
    model: str
    tools_used: tuple[str, ...]
    latency_ms: float
    ok: bool = True
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tools_used"] = list(self.tools_used)
        return data


class TraceStore:
    """Thread-safe bounded in-memory trace store with secret redaction."""

    def __init__(self, *, max_entries: int = 200) -> None:
        self._lock = threading.Lock()
        self._entries: deque[TurnTrace] = deque(maxlen=max(1, int(max_entries)))
        self._next_id = 1

    def record(
        self,
        *,
        user_text: str,
        reply: str,
        model: str = "",
        tools_used: tuple[str, ...] | list[str] = (),
        latency_ms: float = 0.0,
        ok: bool = True,
        error: str = "",
    ) -> TurnTrace:
        """Record a redacted turn trace and return it."""
        with self._lock:
            trace = TurnTrace(
                turn_id=self._next_id,
                timestamp=time.time(),
                user_text=redact_text(user_text),
                reply=redact_text(reply),
                model=model,
                tools_used=tuple(tools_used),
                latency_ms=round(float(latency_ms), 2),
                ok=bool(ok),
                error=redact_text(error) if error else "",
            )
            self._next_id += 1
            self._entries.append(trace)
            return trace

    def recent(self, limit: int = 50) -> list[TurnTrace]:
        """Return the most recent traces, newest first."""
        cap = max(1, int(limit))
        with self._lock:
            items = list(self._entries)
        return list(reversed(items[-cap:]))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
