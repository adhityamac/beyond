"""Lightweight LLM benchmark for tool selection, TTFT latency, and GPU residency."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import json
import sys
import time
from typing import Any

from beyond.agent.router import select_tools


def open_app(app_name: str) -> str:
    """Open a desktop application by name (mock)."""
    return f"mock: opened {app_name}"


def system_status() -> str:
    """Check current CPU, RAM, and battery status (mock)."""
    return "mock: status ok"


def set_timer(seconds: int) -> str:
    """Set a countdown timer for the given number of seconds (mock)."""
    return f"mock: timer {seconds}s"


def remember(fact: str) -> str:
    """Remember a user fact or preference in long-term memory (mock)."""
    return f"mock: remembered {fact}"


MOCK_TOOL_MAP: dict[str, Callable[..., Any]] = {
    fn.__name__: fn for fn in (open_app, system_status, set_timer, remember)
}

CASES: list[tuple[str, str | None]] = [
    ("open notepad", "open_app"),
    ("check system status", "system_status"),
    ("set timer 10 seconds", "set_timer"),
    ("what is 2 plus 2", None),
    ("remember my favorite color is blue", "remember"),
]


@dataclass(frozen=True, slots=True)
class _MockFunc:
    name: str


@dataclass(frozen=True, slots=True)
class _MockToolCall:
    function: _MockFunc


@dataclass(frozen=True, slots=True)
class _MockMessage:
    content: str = ""
    tool_calls: tuple[_MockToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class _MockChunk:
    message: _MockMessage
    done: bool = False
    eval_count: int = 0
    eval_duration: int = 0


@dataclass(frozen=True, slots=True)
class _MockPsModel:
    model: str
    size: int
    size_vram: int


@dataclass(frozen=True, slots=True)
class _MockPsResponse:
    models: tuple[_MockPsModel, ...]


def _mock_chat(**kwargs: Any) -> Any:
    """Deterministic mock matching Ollama chat streaming and warmup signatures."""
    if not kwargs.get("stream", False):
        return _MockChunk(message=_MockMessage(content="ok"), done=True, eval_count=1, eval_duration=1_000_000)

    messages = kwargs.get("messages") or []
    prompt = str(messages[-1].get("content", "")) if messages else ""
    tools = kwargs.get("tools") or []
    tool_names = {getattr(fn, "__name__", "") for fn in tools}

    expected_tool: str | None = None
    for case_prompt, exp in CASES:
        if case_prompt == prompt and exp in tool_names:
            expected_tool = exp
            break

    def _stream() -> Iterable[_MockChunk]:
        if expected_tool is not None:
            yield _MockChunk(
                message=_MockMessage(tool_calls=(_MockToolCall(function=_MockFunc(name=expected_tool)),)),
                done=False,
            )
            yield _MockChunk(message=_MockMessage(content=""), done=True, eval_count=12, eval_duration=200_000_000)
        else:
            yield _MockChunk(message=_MockMessage(content="4"), done=False)
            yield _MockChunk(message=_MockMessage(content=""), done=True, eval_count=8, eval_duration=120_000_000)

    return _stream()


def _mock_ps(model: str) -> _MockPsResponse:
    size = 3_725_863_155
    return _MockPsResponse(models=(_MockPsModel(model=model, size=size, size_vram=size),))


def _bench_prompt(
    model: str,
    prompt: str,
    expected: str | None,
    chat_fn: Callable[..., Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    actual_tool: str | None = None
    eval_count = 0
    eval_duration_ns = 0

    routed = select_tools(prompt, MOCK_TOOL_MAP)
    chat_kw: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "think": False,
        "stream": True,
    }
    if routed:
        chat_kw["tools"] = routed

    for chunk in chat_fn(**chat_kw):
        msg = chunk.message
        if ttft_ms is None and (msg.content or msg.tool_calls):
            ttft_ms = (time.perf_counter() - t0) * 1000.0
        if msg.tool_calls and actual_tool is None:
            actual_tool = msg.tool_calls[0].function.name
        if chunk.done:
            eval_count = chunk.eval_count or 0
            eval_duration_ns = chunk.eval_duration or 0

    total_s = time.perf_counter() - t0
    if ttft_ms is None:
        ttft_ms = total_s * 1000.0
    tok_s = (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns > 0 else 0.0

    return {
        "prompt": prompt,
        "expected_tool": expected,
        "actual_tool": actual_tool,
        "correct": actual_tool == expected,
        "ttft_ms": round(ttft_ms, 3),
        "tok_s": round(tok_s, 1),
    }


def _check_gpu(model: str, ps_fn: Callable[[], Any]) -> dict[str, Any]:
    ps = ps_fn()
    for m in ps.models:
        if m.model == model or m.model.startswith(f"{model}:"):
            size = int(m.size or 0)
            vram = int(m.size_vram or 0)
            pct = round((100.0 * vram / size), 1) if size > 0 else 0.0
            return {
                "size_bytes": size,
                "size_vram_bytes": vram,
                "gpu_pct": pct,
                "gpu_100_pct": size > 0 and vram == size,
            }
    return {
        "size_bytes": 0,
        "size_vram_bytes": 0,
        "gpu_pct": 0.0,
        "gpu_100_pct": False,
    }


def benchmark_llm(
    model: str,
    chat_fn: Callable[..., Any],
    ps_fn: Callable[[], Any],
    *,
    cases: Sequence[tuple[str, str | None]] = CASES,
    warmup: bool = True,
) -> dict[str, Any]:
    """Run LLM TTFT, token throughput, tool-selection, and GPU residency benchmark."""
    if warmup:
        chat_fn(model=model, messages=[{"role": "user", "content": "hi"}], think=False)

    results = [_bench_prompt(model, prompt, exp, chat_fn) for prompt, exp in cases]
    gpu = _check_gpu(model, ps_fn)

    avg_ttft = round(sum(r["ttft_ms"] for r in results) / len(results), 3) if results else 0.0
    nonzero_tok = [r["tok_s"] for r in results if r["tok_s"] > 0]
    avg_tok_s = round(sum(nonzero_tok) / len(nonzero_tok), 1) if nonzero_tok else 0.0
    tool_score = sum(1 for r in results if r["correct"])

    return {
        "model": model,
        "ttft_ms": avg_ttft,
        "tok_s": avg_tok_s,
        "tool_score": tool_score,
        "tool_total": len(cases),
        **gpu,
        "results": results,
    }


def run_mock_bench(model: str = "mock-llm") -> dict[str, Any]:
    """Run a deterministic offline LLM benchmark without an Ollama server."""
    result = benchmark_llm(model, _mock_chat, lambda: _mock_ps(model), warmup=True)
    result["mode"] = "mock"
    return result


def run_bench(model: str = "qwen35-abl-32k") -> dict[str, Any]:
    """Run live LLM benchmark against the local Ollama server."""
    import ollama

    result = benchmark_llm(model, ollama.chat, ollama.ps, warmup=True)
    result["mode"] = "live"
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for LLM benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark LLM TTFT, tool selection, and GPU residency.")
    parser.add_argument("--mock", action="store_true", help="Run deterministic offline mock benchmark.")
    parser.add_argument("--model", default="qwen35-abl-32k", help="Model name to benchmark.")
    args = parser.parse_args(argv)

    result = run_mock_bench(args.model) if args.mock else run_bench(args.model)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
