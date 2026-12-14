"""Lightweight TTS benchmark measuring first-audio latency and real-time factor (RTF)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
import json
import sys
import time
from typing import Any

import numpy as np

DEFAULT_SAMPLE_RATE = 24000
DEFAULT_PROMPTS: tuple[str, ...] = (
    "Opening notepad.",
    "System status is nominal with plenty of memory available.",
    "Timer set for ten seconds.",
)


def _to_samples_and_sr(item: Any, default_sr: int) -> tuple[np.ndarray, int]:
    """Normalize Audio, (samples, sr) tuple, or raw array into (1-D float32, sr)."""
    if hasattr(item, "samples") and hasattr(item, "sample_rate"):
        return np.asarray(item.samples, dtype=np.float32).reshape(-1), int(item.sample_rate)
    if isinstance(item, tuple) and len(item) == 2:
        samples, sr = item
        return np.asarray(samples, dtype=np.float32).reshape(-1), int(sr)
    return np.asarray(item, dtype=np.float32).reshape(-1), default_sr


def _bench_single(
    synth_fn: Callable[[str], Any],
    text: str,
    default_sr: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = synth_fn(text)
    first_audio_s: float | None = None
    total_samples = 0
    sample_rate = default_sr

    if out is None:
        total_s = time.perf_counter() - t0
        return {
            "text": text,
            "ok": False,
            "first_audio_ms": round(total_s * 1000.0, 3),
            "total_latency_ms": round(total_s * 1000.0, 3),
            "audio_duration_s": 0.0,
            "sample_rate": sample_rate,
            "sample_count": 0,
        }

    is_stream = isinstance(out, Iterable) and not isinstance(out, (tuple, list, bytes, str, np.ndarray))
    if is_stream and not hasattr(out, "samples"):
        for chunk in out:
            if chunk is None:
                continue
            arr, sr = _to_samples_and_sr(chunk, default_sr)
            if arr.size > 0 and first_audio_s is None:
                first_audio_s = time.perf_counter() - t0
            total_samples += arr.size
            sample_rate = sr
        total_s = time.perf_counter() - t0
    else:
        arr, sample_rate = _to_samples_and_sr(out, default_sr)
        total_samples = arr.size
        total_s = time.perf_counter() - t0
        if total_samples > 0:
            first_audio_s = total_s

    if first_audio_s is None:
        first_audio_s = total_s

    audio_duration_s = (total_samples / sample_rate) if (sample_rate > 0 and total_samples > 0) else 0.0
    return {
        "text": text,
        "ok": total_samples > 0,
        "first_audio_ms": round(first_audio_s * 1000.0, 3),
        "total_latency_ms": round(total_s * 1000.0, 3),
        "audio_duration_s": round(audio_duration_s, 4),
        "sample_rate": sample_rate,
        "sample_count": total_samples,
    }


def benchmark_tts(
    synth_fn: Callable[[str], Any],
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> dict[str, Any]:
    """Benchmark TTS first-audio latency and RTF across ``prompts``."""
    results = [_bench_single(synth_fn, prompt, sample_rate) for prompt in prompts]
    ok_results = [r for r in results if r["ok"]]
    total_audio_s = sum(r["audio_duration_s"] for r in ok_results)
    total_synth_s = sum(r["total_latency_ms"] for r in ok_results) / 1000.0
    avg_first_ms = (
        round(sum(r["first_audio_ms"] for r in ok_results) / len(ok_results), 3)
        if ok_results
        else 0.0
    )
    avg_total_ms = (
        round(sum(r["total_latency_ms"] for r in ok_results) / len(ok_results), 3)
        if ok_results
        else 0.0
    )
    rtf = round(total_synth_s / total_audio_s, 4) if total_audio_s > 0.0 else 0.0

    return {
        "prompt_count": len(results),
        "success_count": len(ok_results),
        "first_audio_ms": avg_first_ms,
        "total_latency_ms": avg_total_ms,
        "audio_duration_s": round(total_audio_s, 4),
        "rtf": rtf,
        "results": results,
    }


def _mock_synth(text: str, sample_rate: int = DEFAULT_SAMPLE_RATE) -> tuple[np.ndarray, int] | None:
    """Deterministic offline mock TTS generating a short tone proportional to text length."""
    if not text or not text.strip():
        return None
    duration_s = min(1.5, max(0.2, len(text.split()) * 0.1))
    num_samples = max(1, int(sample_rate * duration_s))
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    samples = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    return samples, sample_rate


def run_mock_bench(
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> dict[str, Any]:
    """Run deterministic offline TTS benchmark without audio hardware or network."""
    result = benchmark_tts(
        lambda text: _mock_synth(text, sample_rate=sample_rate),
        prompts=prompts,
        sample_rate=sample_rate,
    )
    result["mode"] = "mock"
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for TTS benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark TTS first-audio latency and RTF.")
    parser.add_argument("--mock", action="store_true", help="Run deterministic offline mock benchmark.")
    parser.add_argument(
        "--backend",
        choices=("sapi", "kokoro"),
        default="sapi",
        help="Live TTS backend when --mock is not set.",
    )
    args = parser.parse_args(argv)

    if args.mock:
        result = run_mock_bench()
        print(json.dumps(result, indent=2))
        return 0 if result["success_count"] == result["prompt_count"] else 1

    from beyond.tts_synth import synthesize_local_neural, synthesize_sapi

    synth_fn = synthesize_sapi if args.backend == "sapi" else synthesize_local_neural
    result = benchmark_tts(synth_fn)
    result["mode"] = f"live:{args.backend}"
    print(json.dumps(result, indent=2))
    return 0 if result["success_count"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
