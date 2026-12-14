"""Bounded multi-step Deep Research runner for Beyond."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

__all__ = ["DeepResearchAgent", "ResearchReport"]


@dataclass(frozen=True, slots=True)
class ResearchReport:
    """Structured output of a multi-step research run."""

    query: str
    sub_queries: tuple[str, ...]
    findings: tuple[str, ...]
    summary: str


class DeepResearchAgent:
    """Decomposes a topic, gathers bounded evidence, and synthesizes a report."""

    def __init__(
        self,
        search_fn: Callable[[str], str],
        synthesize_fn: Callable[[str, Sequence[str]], str] | None = None,
        *,
        max_steps: int = 3,
    ) -> None:
        self._search_fn = search_fn
        self._synthesize_fn = synthesize_fn
        self._max_steps = max(1, min(6, int(max_steps)))

    def plan_queries(self, topic: str) -> tuple[str, ...]:
        """Generate bounded sub-queries for ``topic``."""
        clean = " ".join((topic or "").split())
        if not clean:
            return ()
        candidates = (
            clean,
            f"{clean} overview key facts",
            f"{clean} limitations tradeoffs",
        )
        return candidates[: self._max_steps]

    def run(self, topic: str) -> ResearchReport:
        """Execute bounded search steps and synthesize findings."""
        sub_queries = self.plan_queries(topic)
        if not sub_queries:
            return ResearchReport(query="", sub_queries=(), findings=(), summary="No topic provided.")

        findings: list[str] = []
        for q in sub_queries:
            try:
                res = str(self._search_fn(q) or "").strip()
            except Exception as exc:
                res = f"Search error for '{q}': {exc}"
            if res:
                findings.append(f"[{q}]\n{res[:1500]}")

        if self._synthesize_fn is not None:
            summary = str(self._synthesize_fn(topic, findings))
        else:
            summary = "\n\n".join(findings) if findings else "No findings gathered."

        return ResearchReport(
            query=topic,
            sub_queries=sub_queries,
            findings=tuple(findings),
            summary=summary,
        )
