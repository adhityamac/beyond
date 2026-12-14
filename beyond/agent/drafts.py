"""Two-turn deterministic draft-and-hold confirmation store for voice/chat actions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re
import time

__all__ = ["DraftStore", "PendingDraft", "is_draft_yes"]

_DRAFT_YES_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|ok(?:ay)?|sure|send(?:\s+it|\s+now)?|go\s+ahead|"
    r"confirm(?:ed)?|do\s+it|proceed)\b[\s.!,]*(?:please|beyond)?[\s.!]*$",
    re.I,
)


def is_draft_yes(text: str) -> bool:
    """Return True only when ``text`` is an explicit affirmative confirmation."""
    return bool(_DRAFT_YES_RE.match(text or ""))


@dataclass(frozen=True, slots=True)
class PendingDraft:
    """A held side-effecting draft awaiting next-turn user confirmation."""

    kind: str
    target: str
    summary: str
    execute_fn: Callable[[], str]
    created_at: float
    timeout_s: float = 60.0


class DraftStore:
    """Holds at most one pending draft per session; anything other than yes discards it."""

    def __init__(self, *, now_fn: Callable[[], float] | None = None) -> None:
        self._now_fn = now_fn or time.monotonic
        self._pending: PendingDraft | None = None

    @property
    def has_pending(self) -> bool:
        """Return True if a draft is currently held."""
        return self._pending is not None

    @property
    def pending(self) -> PendingDraft | None:
        """Return the currently held draft, if any."""
        return self._pending

    def clear(self) -> None:
        """Discard any pending draft."""
        self._pending = None

    def hold(
        self,
        kind: str,
        target: str,
        summary: str,
        execute_fn: Callable[[], str],
        *,
        timeout_s: float = 60.0,
    ) -> PendingDraft:
        """Store a draft to be executed only on explicit next-turn confirmation."""
        draft = PendingDraft(
            kind=kind,
            target=target,
            summary=summary,
            execute_fn=execute_fn,
            created_at=self._now_fn(),
            timeout_s=float(timeout_s),
        )
        self._pending = draft
        return draft

    def try_resolve(self, user_text: str) -> tuple[bool, str, PendingDraft | None]:
        """Resolve the held draft against ``user_text``.

        Returns:
            ``(executed, reply_text, draft)``. If no draft is pending, returns
            ``(False, "", None)``.
        """
        draft = self._pending
        if draft is None:
            return False, "", None
        self._pending = None

        if self._now_fn() - draft.created_at > draft.timeout_s:
            return False, f"Draft {draft.kind} timed out and was discarded.", draft

        if not is_draft_yes(user_text):
            return False, f"Draft {draft.kind} discarded.", draft

        try:
            result = str(draft.execute_fn())
        except Exception as exc:
            return False, f"Draft {draft.kind} failed: {exc}", draft
        return True, result, draft
