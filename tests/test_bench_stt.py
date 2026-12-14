"""Tests for bench/bench_stt.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from bench.bench_stt import benchmark_stt, main, run_mock_bench
from beyond.core.types import Audio

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_benchmark_stt_metrics_and_tuple_vad() -> None:
    sr = 16000
    chunks = [np.ones(1600, dtype=np.float32) * 0.2, np.zeros(1600, dtype=np.float32)]
    seen_audio: list[np.ndarray] = []

    def fake_vad(chunk: np.ndarray) -> tuple[bool, float]:
        is_speech = float(np.max(np.abs(chunk))) > 0.05
        return is_speech, float(np.max(np.abs(chunk)))

    def fake_stt(audio: np.ndarray) -> str:
        seen_audio.append(audio)
        return "test transcript"

    res = benchmark_stt(fake_stt, fake_vad, chunks, sample_rate=sr)

    assert res["transcript"] == "test transcript"
    assert res["chunk_count"] == 2
    assert res["speech_chunks"] == 1
    assert res["audio_duration_s"] == 0.2
    assert res["vad_latency_ms"] >= 0.0
    assert res["vad_avg_ms"] >= 0.0
    assert res["stt_latency_ms"] >= 0.0
    assert res["total_latency_ms"] >= 0.0
    assert res["rtf"] >= 0.0
    assert len(seen_audio) == 1
    assert seen_audio[0].size == 3200


def test_benchmark_stt_bool_vad_and_none_vad() -> None:
    chunks = [np.ones(800, dtype=np.float32) for _ in range(3)]

    res_bool = benchmark_stt(lambda a: "ok", lambda c: True, chunks, sample_rate=16000)
    assert res_bool["speech_chunks"] == 3
    assert res_bool["chunk_count"] == 3

    res_none = benchmark_stt(lambda a: "ok", None, chunks, sample_rate=16000)
    assert res_none["speech_chunks"] == 3
    assert res_none["vad_latency_ms"] == 0.0
    assert res_none["vad_avg_ms"] == 0.0


def test_benchmark_stt_audio_dataclass_chunks() -> None:
    chunks = [
        Audio(samples=np.ones(8000, dtype=np.float32), sample_rate=8000),
        Audio(samples=np.zeros(8000, dtype=np.float32), sample_rate=8000),
    ]
    res = benchmark_stt(lambda a: "audio obj", lambda c: (True, 1.0), chunks)
    assert res["transcript"] == "audio obj"
    assert res["audio_duration_s"] == 2.0
    assert res["chunk_count"] == 2


def test_benchmark_stt_empty_chunks() -> None:
    called = False

    def fake_stt(_audio: np.ndarray) -> str:
        nonlocal called
        called = True
        return "should not run"

    res = benchmark_stt(fake_stt, lambda c: (True, 1.0), [])
    assert not called
    assert res["transcript"] == ""
    assert res["audio_duration_s"] == 0.0
    assert res["chunk_count"] == 0
    assert res["speech_chunks"] == 0
    assert res["vad_latency_ms"] == 0.0
    assert res["stt_latency_ms"] == 0.0
    assert res["rtf"] == 0.0


def test_benchmark_stt_exact_timing_math(monkeypatch) -> None:
    # Two chunks of 0.5s each (1.0s total).
    # VAD calls take 0.010s and 0.020s; STT call takes 0.250s -> RTF = 0.25.
    times = iter([10.0, 10.010, 20.0, 20.020, 30.0, 30.250])
    monkeypatch.setattr("bench.bench_stt.time.perf_counter", lambda: next(times))

    chunks = [np.ones(8000, dtype=np.float32), np.ones(8000, dtype=np.float32)]
    res = benchmark_stt(lambda a: "hello", lambda c: (True, 0.9), chunks, sample_rate=16000)

    assert res["audio_duration_s"] == 1.0
    assert res["vad_latency_ms"] == 30.0
    assert res["vad_avg_ms"] == 15.0
    assert res["stt_latency_ms"] == 250.0
    assert res["total_latency_ms"] == 280.0
    assert res["rtf"] == 0.25


def test_mock_mode_deterministic(capsys) -> None:
    rc1 = main(["--mock", "--chunks", "6", "--sample-rate", "16000"])
    out1 = json.loads(capsys.readouterr().out)
    rc2 = main(["--mock", "--chunks", "6", "--sample-rate", "16000"])
    out2 = json.loads(capsys.readouterr().out)

    assert rc1 == 0
    assert rc2 == 0
    assert out1["mode"] == "mock"
    assert out1["transcript"] == "hello beyond"
    assert out1["chunk_count"] == 6
    assert out1["speech_chunks"] == 3
    assert out1["audio_duration_s"] == 0.6
    for key in ("mode", "transcript", "chunk_count", "speech_chunks", "audio_duration_s"):
        assert out1[key] == out2[key]

    direct = run_mock_bench(chunks=4)
    assert direct["chunk_count"] == 4
    assert direct["speech_chunks"] == 2


def test_mock_cli_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "bench" / "bench_stt.py"), "--mock"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "mock"
    assert payload["transcript"] == "hello beyond"
    assert payload["chunk_count"] == 10
    assert payload["speech_chunks"] == 5
    assert payload["audio_duration_s"] == 1.0
    assert payload["rtf"] >= 0.0
