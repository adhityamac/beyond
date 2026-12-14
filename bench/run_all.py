"""Unified reproducible benchmark runner for STT, LLM TTFT, TTS first-audio, and tool routing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from bench import bench_llm, bench_routing, bench_stt, bench_tts

DEFAULT_BASELINE_PATH = Path(__file__).with_name("baseline.json")


def _evaluate_checks(
    stt: dict[str, Any],
    llm: dict[str, Any],
    tts: dict[str, Any],
    routing: dict[str, Any],
    *,
    mock: bool,
) -> dict[str, bool]:
    stt_ok = (
        bool(stt.get("transcript"))
        and int(stt.get("chunk_count", 0)) > 0
        and float(stt.get("stt_latency_ms", -1.0)) >= 0.0
    )
    llm_ok = (
        int(llm.get("tool_total", 0)) > 0
        and float(llm.get("ttft_ms", -1.0)) >= 0.0
        and (
            int(llm.get("tool_score", 0)) == int(llm.get("tool_total", 0))
            if mock
            else int(llm.get("tool_score", 0)) > 0
        )
        and (bool(llm.get("gpu_100_pct")) if mock else True)
    )
    tts_ok = (
        int(tts.get("prompt_count", 0)) > 0
        and int(tts.get("success_count", 0)) == int(tts.get("prompt_count", 0))
        and float(tts.get("first_audio_ms", -1.0)) >= 0.0
        and float(tts.get("audio_duration_s", 0.0)) > 0.0
    )
    routing_ok = (
        int(routing.get("total", 0)) > 0
        and float(routing.get("accuracy", 0.0)) >= 1.0
    )
    return {
        "stt": stt_ok,
        "llm": llm_ok,
        "tts": tts_ok,
        "routing": routing_ok,
    }


def _load_baseline(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_suite(
    *,
    mock: bool = True,
    model: str = "qwen35-abl-32k",
    baseline_path: Path | None = DEFAULT_BASELINE_PATH,
) -> dict[str, Any]:
    """Run all four benchmarks and return aggregated metrics and smoke-check status."""
    if mock:
        stt = bench_stt.run_mock_bench()
        llm = bench_llm.run_mock_bench()
        tts = bench_tts.run_mock_bench()
        routing = bench_routing.run_mock_bench()
    else:
        from beyond.adapters.stt_whisper import WhisperSTTAdapter
        from beyond.tts_synth import synthesize_sapi
        from beyond.vad import VoiceActivityDetector
        from beyond.voice_in import load_whisper

        vad = VoiceActivityDetector(sample_rate=bench_stt.DEFAULT_SAMPLE_RATE)
        stt_adapter = WhisperSTTAdapter(load_whisper(), sample_rate=bench_stt.DEFAULT_SAMPLE_RATE)
        chunks = bench_stt._make_mock_chunks(num_chunks=10, sample_rate=bench_stt.DEFAULT_SAMPLE_RATE)
        stt = bench_stt.benchmark_stt(
            stt_adapter.transcribe,
            vad.is_speech,
            chunks,
            sample_rate=bench_stt.DEFAULT_SAMPLE_RATE,
        )
        stt["mode"] = "live"
        llm = bench_llm.run_bench(model=model)
        tts = bench_tts.benchmark_tts(synthesize_sapi)
        tts["mode"] = "live:sapi"
        routing = bench_routing.run_mock_bench()

    checks = _evaluate_checks(stt, llm, tts, routing, mock=mock)
    passed = all(checks.values())

    report: dict[str, Any] = {
        "mode": "mock" if mock else "live",
        "passed": passed,
        "checks": checks,
        "summary": {
            "stt_latency_ms": stt.get("stt_latency_ms"),
            "stt_rtf": stt.get("rtf"),
            "llm_ttft_ms": llm.get("ttft_ms"),
            "llm_tok_s": llm.get("tok_s"),
            "tts_first_audio_ms": tts.get("first_audio_ms"),
            "tts_rtf": tts.get("rtf"),
            "routing_accuracy": routing.get("accuracy"),
        },
        "stt": stt,
        "llm": llm,
        "tts": tts,
        "routing": routing,
    }

    baseline = _load_baseline(baseline_path)
    if baseline is not None:
        report["baseline"] = {
            "model": baseline.get("model"),
            "ttft_ms": baseline.get("ttft_ms"),
            "tok_s": baseline.get("tok_s"),
            "tool_score": baseline.get("tool_score"),
            "tool_total": baseline.get("tool_total"),
            "gpu_100_pct": baseline.get("gpu_100_pct"),
        }
    return report


def run_smoke_suite() -> dict[str, Any]:
    """Run deterministic offline smoke suite suitable for CI and ``beyond check``."""
    return run_suite(mock=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the unified Beyond benchmark suite."""
    parser = argparse.ArgumentParser(description="Run Beyond STT, LLM, TTS, and routing benchmarks.")
    parser.add_argument(
        "--mock",
        "--smoke",
        dest="mock",
        action="store_true",
        help="Run deterministic offline smoke benchmarks (CI-safe).",
    )
    parser.add_argument("--model", default="qwen35-abl-32k", help="Ollama model name for live LLM bench.")
    args = parser.parse_args(argv)

    report = run_suite(mock=args.mock, model=args.model)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
