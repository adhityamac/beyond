"""Deterministic tool-routing accuracy and latency benchmark."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import json
import sys
import time
from typing import Any

from beyond.agent.router import MAX_ROUTED_TOOLS, select_tools
from beyond.tools.meta import tool


def _make_mock_tool(fn_name: str, group: str, tier: int = 0) -> Callable[..., str]:
    @tool(tier=tier, group=group, timeout=5.0, name=fn_name)
    def _stub(*_args: Any, **_kwargs: Any) -> str:
        return f"mock:{fn_name}"

    _stub.__name__ = fn_name
    return _stub


MOCK_TOOLS: dict[str, Callable[..., Any]] = {
    "open_app": _make_mock_tool("open_app", "apps", tier=1),
    "system_status": _make_mock_tool("system_status", "system", tier=0),
    "volume_control": _make_mock_tool("volume_control", "system", tier=1),
    "set_timer": _make_mock_tool("set_timer", "timers", tier=0),
    "remember": _make_mock_tool("remember", "memory", tier=0),
    "search_web": _make_mock_tool("search_web", "web", tier=0),
    "inspect_screen": _make_mock_tool("inspect_screen", "vision", tier=0),
    "focus_window": _make_mock_tool("focus_window", "windows", tier=1),
    "find_file": _make_mock_tool("find_file", "files", tier=0),
    "run_routine": _make_mock_tool("run_routine", "routines", tier=1),
}

ROUTING_CASES: tuple[tuple[str, str | None], ...] = (
    ("open notepad", "open_app"),
    ("check system status", "system_status"),
    ("turn the volume up", "volume_control"),
    ("set timer 10 seconds", "set_timer"),
    ("remember my favorite color is blue", "remember"),
    ("search the web for python docs", "search_web"),
    ("inspect the screen for errors", "inspect_screen"),
    ("focus window terminal", "focus_window"),
    ("find file report on desktop", "find_file"),
    ("run routine focus mode", "run_routine"),
    ("what is 2 plus 2", None),
    ("tell me a short joke", None),
)


def benchmark_routing(
    tools: Mapping[str, Callable[..., Any]] = MOCK_TOOLS,
    cases: Sequence[tuple[str, str | None]] = ROUTING_CASES,
    *,
    max_tools: int = MAX_ROUTED_TOOLS,
) -> dict[str, Any]:
    """Benchmark ``select_tools`` accuracy, cap compliance, and latency."""
    results: list[dict[str, Any]] = []
    total_ms = 0.0

    for prompt, expected in cases:
        t0 = time.perf_counter()
        routed = select_tools(prompt, tools, max_tools=max_tools)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed_ms

        routed_names = [getattr(fn, "__name__", "") for fn in routed]
        within_cap = len(routed_names) <= max_tools
        if expected is None:
            matched = len(routed_names) == 0
        else:
            matched = expected in routed_names

        results.append(
            {
                "prompt": prompt,
                "expected_tool": expected,
                "routed_tools": routed_names,
                "correct": matched and within_cap,
                "within_cap": within_cap,
                "latency_ms": round(elapsed_ms, 4),
            }
        )

    total = len(results)
    score = sum(1 for r in results if r["correct"])
    accuracy = round(score / total, 4) if total > 0 else 0.0
    avg_ms = round(total_ms / total, 4) if total > 0 else 0.0

    return {
        "mode": "mock",
        "score": score,
        "total": total,
        "accuracy": accuracy,
        "avg_latency_ms": avg_ms,
        "max_tools": max_tools,
        "results": results,
    }


def run_mock_bench() -> dict[str, Any]:
    """Run deterministic offline tool-routing benchmark."""
    return benchmark_routing()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for tool-routing benchmark."""
    parser = argparse.ArgumentParser(description="Benchmark tool-routing accuracy and latency.")
    parser.add_argument("--mock", action="store_true", help="Run deterministic offline benchmark.")
    parser.add_argument("--min-accuracy", type=float, default=1.0, help="Minimum required accuracy [0..1].")
    args = parser.parse_args(argv)

    result = run_mock_bench()
    print(json.dumps(result, indent=2))
    return 0 if result["accuracy"] >= args.min_accuracy else 1


if __name__ == "__main__":
    sys.exit(main())
