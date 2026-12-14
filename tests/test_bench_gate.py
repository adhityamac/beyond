"""Gate tests for the reproducible bench/ suite and offline smoke checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bench import bench_llm, bench_routing, bench_stt, bench_tts, run_all


def test_bench_stt_mock_smoke(capsys) -> None:
    result = bench_stt.run_mock_bench(chunks=6)
    assert result["mode"] == "mock"
    assert result["chunk_count"] == 6
    assert result["speech_chunks"] == 3
    assert result["transcript"] == "hello beyond"
    assert result["stt_latency_ms"] >= 0.0
    assert result["rtf"] >= 0.0

    rc = bench_stt.main(["--mock", "--chunks", "4"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["chunk_count"] == 4


def test_bench_llm_mock_smoke(capsys) -> None:
    result = bench_llm.run_mock_bench("mock-qwen")
    assert result["mode"] == "mock"
    assert result["model"] == "mock-qwen"
    assert result["tool_score"] == result["tool_total"] == len(bench_llm.CASES)
    assert result["ttft_ms"] >= 0.0
    assert result["tok_s"] > 0.0
    assert result["gpu_100_pct"] is True

    rc = bench_llm.main(["--mock", "--model", "mock-qwen"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tool_score"] == payload["tool_total"]


def test_bench_tts_mock_and_streaming(capsys) -> None:
    result = bench_tts.run_mock_bench()
    assert result["mode"] == "mock"
    assert result["prompt_count"] == len(bench_tts.DEFAULT_PROMPTS)
    assert result["success_count"] == result["prompt_count"]
    assert result["first_audio_ms"] >= 0.0
    assert result["audio_duration_s"] > 0.0
    assert result["rtf"] >= 0.0

    def _stream_synth(_text: str):
        yield np.ones(1200, dtype=np.float32), 24000
        yield np.ones(1200, dtype=np.float32), 24000

    stream_res = bench_tts.benchmark_tts(_stream_synth, prompts=("hi",))
    assert stream_res["success_count"] == 1
    assert stream_res["results"][0]["sample_count"] == 2400
    assert stream_res["first_audio_ms"] <= stream_res["total_latency_ms"]

    fail_res = bench_tts.benchmark_tts(lambda _t: None, prompts=("hi",))
    assert fail_res["success_count"] == 0

    rc = bench_tts.main(["--mock"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["success_count"] == payload["prompt_count"]


def test_bench_routing_accuracy_and_cap(capsys) -> None:
    result = bench_routing.run_mock_bench()
    assert result["mode"] == "mock"
    assert result["total"] == len(bench_routing.ROUTING_CASES)
    assert result["score"] == result["total"]
    assert result["accuracy"] == 1.0
    assert result["avg_latency_ms"] >= 0.0
    assert all(r["within_cap"] for r in result["results"])

    rc = bench_routing.main(["--mock", "--min-accuracy", "1.0"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["accuracy"] == 1.0


def test_run_all_smoke_suite_and_cli(capsys) -> None:
    report = run_all.run_smoke_suite()
    assert report["mode"] == "mock"
    assert report["passed"] is True
    assert report["checks"] == {"stt": True, "llm": True, "tts": True, "routing": True}
    assert set(report["summary"]) == {
        "stt_latency_ms",
        "stt_rtf",
        "llm_ttft_ms",
        "llm_tok_s",
        "tts_first_audio_ms",
        "tts_rtf",
        "routing_accuracy",
    }
    assert report["baseline"]["gpu_100_pct"] is True

    rc = run_all.main(["--mock"])
    assert rc == 0
    cli_report = json.loads(capsys.readouterr().out)
    assert cli_report["passed"] is True


def test_baseline_json_and_file_line_limits() -> None:
    baseline_path = Path("bench/baseline.json")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert baseline["model"]
    assert baseline["ttft_ms"] > 0
    assert baseline["tok_s"] > 0
    assert baseline["tool_score"] == baseline["tool_total"]
    assert baseline["gpu_100_pct"] is True

    for py_file in [*Path("bench").glob("*.py"), Path("tests/test_bench_gate.py")]:
        lines = py_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) < 300, f"{py_file} has {len(lines)} lines (limit < 300)"
