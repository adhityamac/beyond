"""Periodic chunked live partial STT preview emitter during active speech."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from beyond.core.events import EventBus, TurnToken

__all__ = ["PartialEmitter"]


class PartialEmitter:
    """Throttled partial transcription emitter for active speech capture."""

    def __init__(
        self,
        transcribe_fn: Callable[[np.ndarray], str],
        *,
        on_partial: Callable[[str], None] | None = None,
        bus: EventBus | None = None,
        interval_s: float = 0.6,
        min_samples: int = 6400,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._transcribe_fn = transcribe_fn
        self.on_partial = on_partial
        self.bus = bus
        self.interval_s = float(interval_s)
        self.min_samples = max(1, int(min_samples))
        self._clock = clock
        self._last_emit_ts = 0.0
        self._last_text = ""

    def reset(self) -> None:
        """Reset throttle timestamp and last emitted partial text."""
        self._last_emit_ts = 0.0
        self._last_text = ""

    def maybe_emit(self, blocks: Sequence[np.ndarray]) -> str | None:
        """Transcribe accumulated ``blocks`` and emit a partial preview if due."""
        if self.on_partial is None and self.bus is None:
            return None
        now = self._clock()
        if now - self._last_emit_ts < self.interval_s:
            return None
        if sum(len(b) for b in blocks) < self.min_samples:
            return None

        self._last_emit_ts = now
        try:
            audio = np.concatenate(list(blocks))
            text = self._transcribe_fn(audio).strip()
        except Exception:
            return None

        if not text or text == self._last_text:
            return None
        self._last_text = text

        if self.on_partial is not None:
            try:
                self.on_partial(text)
            except Exception:
                pass
        if self.bus is not None:
            try:
                self.bus.publish(TurnToken(text=text, role="user", done=False))
            except Exception:
                pass
        return text

    def emit_final(self, text: str) -> None:
        """Publish the final Turn transcript token on ``EventBus`` when configured."""
        if self.bus is None or not text:
            return
        try:
            self.bus.publish(TurnToken(text=text, role="user", done=True))
        except Exception:
            pass
