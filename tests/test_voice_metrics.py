"""Tests for beyond.voice_metrics."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import pytest

from beyond.voice_metrics import TurnLatencySample, TurnLatencyTracker


def _make_sample(base: float, *, online: bool = True) -> TurnLatencySample:
    return TurnLatencySample(
        stt_ms=base,
        llm_ttft_ms=base * 2,
        llm_total_ms=base * 4,
        tts_first_audio_ms=base * 1.5,
        total_ms=base * 6,
        online=online,
    )


def test_sample_is_frozen_and_slotted() -> None:
    sample = _make_sample(10.0)
    assert hasattr(sample, "__slots__")
    assert not hasattr(sample, "__dict__")
    with pytest.raises(FrozenInstanceError):
        sample.stt_ms = 99.0  # type: ignore[misc]


def test_empty_tracker_behavior() -> None:
    tracker = TurnLatencyTracker()
    assert tracker.summary() == {}
    assert tracker.recent() == []
    assert tracker.recent(limit=5) == []


def test_invalid_max_samples_raises() -> None:
    with pytest.raises(ValueError):
        TurnLatencyTracker(max_samples=0)
    with pytest.raises(ValueError):
        TurnLatencyTracker(max_samples=-3)


def test_record_and_recent_ordering_and_limits() -> None:
    tracker = TurnLatencyTracker(max_samples=5)
    samples = [_make_sample(float(i), online=(i % 2 == 0)) for i in range(1, 8)]
    for s in samples:
        tracker.record(s)

    # Bounded to max_samples=5 -> keeps 3..7
    all_recent = tracker.recent()
    assert all_recent == samples[2:]
    assert tracker.recent(limit=2) == samples[-2:]
    assert tracker.recent(limit=0) == []
    assert tracker.recent(limit=-1) == []


def test_summary_single_sample() -> None:
    tracker = TurnLatencyTracker()
    sample = TurnLatencySample(
        stt_ms=120.0,
        llm_ttft_ms=250.0,
        llm_total_ms=600.0,
        tts_first_audio_ms=180.0,
        total_ms=900.0,
        online=False,
    )
    tracker.record(sample)

    stats = tracker.summary()
    assert stats["stt_ms_p50"] == pytest.approx(120.0)
    assert stats["stt_ms_p95"] == pytest.approx(120.0)
    assert stats["stt_ms_avg"] == pytest.approx(120.0)
    assert stats["total_ms_p50"] == pytest.approx(900.0)
    assert stats["total_ms_p95"] == pytest.approx(900.0)
    assert stats["total_ms_avg"] == pytest.approx(900.0)


def test_summary_percentiles_and_averages() -> None:
    tracker = TurnLatencyTracker()
    # Record 101 samples with stt_ms = 0..100 for exact percentile checks
    for i in range(101):
        tracker.record(_make_sample(float(i)))

    stats = tracker.summary()
    assert stats["stt_ms_p50"] == pytest.approx(50.0)
    assert stats["stt_ms_p95"] == pytest.approx(95.0)
    assert stats["stt_ms_avg"] == pytest.approx(50.0)

    assert stats["llm_ttft_ms_p50"] == pytest.approx(100.0)
    assert stats["llm_ttft_ms_p95"] == pytest.approx(190.0)
    assert stats["llm_ttft_ms_avg"] == pytest.approx(100.0)

    assert stats["llm_total_ms_p50"] == pytest.approx(200.0)
    assert stats["llm_total_ms_p95"] == pytest.approx(380.0)
    assert stats["llm_total_ms_avg"] == pytest.approx(200.0)

    assert stats["tts_first_audio_ms_p50"] == pytest.approx(75.0)
    assert stats["tts_first_audio_ms_p95"] == pytest.approx(142.5)
    assert stats["tts_first_audio_ms_avg"] == pytest.approx(75.0)

    assert stats["total_ms_p50"] == pytest.approx(300.0)
    assert stats["total_ms_p95"] == pytest.approx(570.0)
    assert stats["total_ms_avg"] == pytest.approx(300.0)
