"""Lightweight STT and VAD benchmark measuring latency and real-time factor (RTF)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

DEFAULT_SAMPLE_RATE = 16000


def _to_samples(chunk: Any, default_sr: int) -> tuple[np.ndarray, int]:
    """Extract 1-D float32 samples and sample rate from a chunk or Audio object."""
    if hasattr(chunk, "samples") and hasattr(chunk, "sample_rate"):
        arr = np.asarray(chunk.samples, dtype=np.float32).reshape(-1)
        return arr, int(chunk.sample_rate)
    return np.asarray(chunk, dtype=np.float32).reshape(-1), default_sr


def _vad_detected(result: Any) -> bool:
    """Normalize VAD output (bool or (bool, score)) to a boolean."""
    if isinstance(result, tuple) and result:
        return bool(result[0])
    return bool(result)


def benchmark_stt(
    stt_fn: Callable[[np.ndarray], str],
    vad_fn: Callable[[Any], Any] | None,
    audio_chunks: Iterable[Any],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> dict[str, Any]:
    """Benchmark VAD and STT latency and real-time factor over ``audio_chunks``."""
    arrays: list[np.ndarray] = []
    total_samples = 0
    sr = sample_rate
    vad_total_s = 0.0
    speech_chunks = 0

    for chunk in audio_chunks:
        arr, chunk_sr = _to_samples(chunk, sample_rate)
        sr = chunk_sr
        arrays.append(arr)
        total_samples += arr.size

        if vad_fn is not None:
            t0 = time.perf_counter()
            vad_res = vad_fn(chunk)
            vad_total_s += time.perf_counter() - t0
            if _vad_detected(vad_res):
                speech_chunks += 1
        else:
            speech_chunks += 1

    chunk_count = len(arrays)
    audio_duration_s = (total_samples / sr) if (sr > 0 and total_samples > 0) else 0.0

    if arrays and total_samples > 0:
        full_audio = np.concatenate(arrays)
        t0 = time.perf_counter()
        transcript = stt_fn(full_audio)
        stt_s = time.perf_counter() - t0
    else:
        transcript = ""
        stt_s = 0.0

    vad_total_ms = vad_total_s * 1000.0
    vad_avg_ms = (vad_total_ms / chunk_count) if chunk_count > 0 else 0.0
    stt_latency_ms = stt_s * 1000.0
    rtf = (stt_s / audio_duration_s) if audio_duration_s > 0.0 else 0.0

    return {
        "transcript": str(transcript),
        "audio_duration_s": round(audio_duration_s, 4),
        "chunk_count": chunk_count,
        "speech_chunks": speech_chunks,
        "vad_latency_ms": round(vad_total_ms, 3),
        "vad_avg_ms": round(vad_avg_ms, 3),
        "stt_latency_ms": round(stt_latency_ms, 3),
        "total_latency_ms": round(vad_total_ms + stt_latency_ms, 3),
        "rtf": round(rtf, 4),
    }


def _make_mock_chunks(num_chunks: int = 10, sample_rate: int = DEFAULT_SAMPLE_RATE) -> list[np.ndarray]:
    """Generate deterministic 100 ms audio chunks alternating silence and speech."""
    chunk_len = max(1, sample_rate // 10)
    t = np.arange(chunk_len, dtype=np.float32) / float(sample_rate)
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    silence = np.zeros(chunk_len, dtype=np.float32)
    return [tone if idx % 2 == 0 else silence for idx in range(num_chunks)]


def _mock_vad(chunk: np.ndarray) -> tuple[bool, float]:
    """Deterministic RMS-based mock VAD."""
    arr = np.asarray(chunk, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
    return rms > 0.01, rms


def _mock_stt(audio: np.ndarray) -> str:
    """Deterministic mock STT returning a fixed transcript for non-empty audio."""
    return "hello beyond" if audio.size > 0 else ""


def run_mock_bench(chunks: int = 10, sample_rate: int = DEFAULT_SAMPLE_RATE) -> dict[str, Any]:
    """Run a deterministic mock STT/VAD benchmark without mic or model downloads."""
    audio_chunks = _make_mock_chunks(num_chunks=chunks, sample_rate=sample_rate)
    result = benchmark_stt(_mock_stt, _mock_vad, audio_chunks, sample_rate=sample_rate)
    result["mode"] = "mock"
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for STT/VAD benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark STT and VAD latency/RTF.")
    parser.add_argument("--mock", action="store_true", help="Run deterministic mock benchmark.")
    parser.add_argument("--chunks", type=int, default=10, help="Number of 100 ms chunks in mock mode.")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Audio sample rate in Hz.")
    args = parser.parse_args(argv)

    if args.mock:
        print(json.dumps(run_mock_bench(chunks=args.chunks, sample_rate=args.sample_rate), indent=2))
        return 0

    from beyond.adapters.stt_whisper import WhisperSTTAdapter
    from beyond.vad import VoiceActivityDetector
    from beyond.voice_in import load_whisper

    vad = VoiceActivityDetector(sample_rate=args.sample_rate)
    stt = WhisperSTTAdapter(load_whisper(), sample_rate=args.sample_rate)
    audio_chunks = _make_mock_chunks(num_chunks=args.chunks, sample_rate=args.sample_rate)
    result = benchmark_stt(stt.transcribe, vad.is_speech, audio_chunks, sample_rate=args.sample_rate)
    result["mode"] = "live"
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
