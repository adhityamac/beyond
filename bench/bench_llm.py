"""Lightweight LLM benchmark for tool selection, latency, and GPU residency."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import ollama

from beyond.router import select_tools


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


MOCK_TOOL_MAP = {fn.__name__: fn for fn in (open_app, system_status, set_timer, remember)}

CASES: list[tuple[str, str | None]] = [
    ("open notepad", "open_app"),
    ("check system status", "system_status"),
    ("set timer 10 seconds", "set_timer"),
    ("what is 2 plus 2", None),
    ("remember my favorite color is blue", "remember"),
]


def _bench_prompt(model: str, prompt: str, expected: str | None) -> dict[str, Any]:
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
    stream = ollama.chat(**chat_kw)
    for chunk in stream:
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
        "ttft_ms": round(ttft_ms, 1),
        "tok_s": round(tok_s, 1),
    }


def _check_gpu(model: str) -> dict[str, Any]:
    ps = ollama.ps()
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


def run_bench(model: str = "qwen35-abl-32k") -> dict[str, Any]:
    # Warm up model residency before timing.
    ollama.chat(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        think=False,
    )

    results = [_bench_prompt(model, prompt, exp) for prompt, exp in CASES]
    gpu = _check_gpu(model)

    avg_ttft = round(sum(r["ttft_ms"] for r in results) / len(results), 1)
    nonzero_tok = [r["tok_s"] for r in results if r["tok_s"] > 0]
    avg_tok_s = round(sum(nonzero_tok) / len(nonzero_tok), 1) if nonzero_tok else 0.0
    tool_score = sum(1 for r in results if r["correct"])

    return {
        "model": model,
        "ttft_ms": avg_ttft,
        "tok_s": avg_tok_s,
        "tool_score": tool_score,
        "tool_total": len(CASES),
        **gpu,
        "results": results,
    }


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "qwen35-abl-32k"
    print(json.dumps(run_bench(model_name), indent=2))
