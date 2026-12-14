"""Turn-level voice pipeline latency metrics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading

_METRIC_FIELDS: tuple[str, ...] = (
    "stt_ms",
    "llm_ttft_ms",
    "llm_total_ms",
    "tts_first_audio_ms",
    "total_ms",
)


@dataclass(frozen=True, slots=True)
class TurnLatencySample:
    """Latency breakdown (in milliseconds) for a single voice turn."""

    stt_ms: float
    llm_ttft_ms: float
    llm_total_ms: float
    tts_first_audio_ms: float
    total_ms: float
    online: bool = True


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty sorted list."""
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


class TurnLatencyTracker:
    """Bounded, thread-safe tracker for recent voice turn latency samples."""

    def __init__(self, max_samples: int = 1000) -> None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self._samples: deque[TurnLatencySample] = deque(maxlen=max_samples)
        self._lock = threading.Lock()

    def record(self, sample: TurnLatencySample) -> None:
        """Record a single turn latency sample."""
        with self._lock:
            self._samples.append(sample)

    def recent(self, limit: int = 20) -> list[TurnLatencySample]:
        """Return up to `limit` most recent samples in chronological order."""
        if limit <= 0:
            return []
        with self._lock:
            if limit >= len(self._samples):
                return list(self._samples)
            return list(self._samples)[-limit:]

    def summary(self) -> dict[str, float]:
        """Return p50, p95, and avg (ms) for each latency metric, or {} if empty."""
        with self._lock:
            snapshot = list(self._samples)
        if not snapshot:
            return {}

        n = len(snapshot)
        result: dict[str, float] = {}
        for field in _METRIC_FIELDS:
            values = sorted(float(getattr(sample, field)) for sample in snapshot)
            result[f"{field}_p50"] = _percentile(values, 50.0)
            result[f"{field}_p95"] = _percentile(values, 95.0)
            result[f"{field}_avg"] = sum(values) / n
        return result


__all__ = ["TurnLatencySample", "TurnLatencyTracker"]
