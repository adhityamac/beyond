"""Self-learning feedback store and prompt hint synthesis for Beyond."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import threading
import time
from typing import Any

from beyond.safety.redact import redact_text

__all__ = ["FeedbackEntry", "FeedbackStore"]


@dataclass(frozen=True, slots=True)
class FeedbackEntry:
    """Single user rating / correction recorded for self-learning."""

    entry_id: int
    timestamp: float
    rating: int
    note: str
    turn_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FeedbackStore:
    """Thread-safe bounded feedback store that derives concise learned hints."""

    def __init__(self, *, max_entries: int = 200) -> None:
        self._lock = threading.Lock()
        self._entries: deque[FeedbackEntry] = deque(maxlen=max(1, int(max_entries)))
        self._next_id = 1

    def record(self, *, rating: int, note: str, turn_id: int = 0) -> FeedbackEntry:
        """Record a rating (-1..+1 or 1..5) and redacted note."""
        clean_note = redact_text(" ".join(str(note).split()))
        clamped_rating = max(-1, min(5, int(rating)))
        with self._lock:
            entry = FeedbackEntry(
                entry_id=self._next_id,
                timestamp=time.time(),
                rating=clamped_rating,
                note=clean_note,
                turn_id=int(turn_id),
            )
            self._next_id += 1
            self._entries.append(entry)
            return entry

    def recent(self, limit: int = 20) -> list[FeedbackEntry]:
        with self._lock:
            items = list(self._entries)
        return items[-max(1, int(limit)) :]

    def learned_hints(self, *, limit: int = 5) -> list[str]:
        """Return deduplicated corrective/preference notes from recent feedback."""
        with self._lock:
            items = list(self._entries)
        hints: list[str] = []
        seen: set[str] = set()
        for entry in reversed(items):
            if not entry.note:
                continue
            key = entry.note.lower()
            if key in seen:
                continue
            seen.add(key)
            hints.append(entry.note)
            if len(hints) >= max(1, int(limit)):
                break
        return hints

    def summary(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._entries)
        total = len(items)
        avg = round(sum(e.rating for e in items) / total, 2) if total else 0.0
        return {"count": total, "avg_rating": avg, "hints": self.learned_hints()}
