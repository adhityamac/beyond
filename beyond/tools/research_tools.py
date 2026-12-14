"""Tools exposing DeepResearchAgent, FeedbackStore, and A2ARegistry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from beyond.agent.a2a import A2ARegistry
from beyond.agent.research import DeepResearchAgent
from beyond.learning import FeedbackStore
from beyond.tools.meta import tool

__all__ = ["make_research_tools"]


def make_research_tools(
    *,
    search_fn: Callable[[str], str],
    synthesize_fn: Callable[[str, list[str]], str] | None = None,
    feedback_store: FeedbackStore | None = None,
    a2a_registry: A2ARegistry | None = None,
) -> tuple[Callable[..., Any], ...]:
    """Build tools for multi-step research, self-learning feedback, and A2A delegation."""
    research_agent = DeepResearchAgent(
        search_fn=search_fn,
        synthesize_fn=synthesize_fn,
        max_steps=4,
    )
    a2a = a2a_registry or A2ARegistry()
    a2a.register_local(
        "research",
        description="Multi-step web research specialist.",
        handler=lambda task: research_agent.run(task).summary,
        capabilities=("web_search", "synthesis"),
    )

    @tool(tier=1, group="web", timeout=45.0)
    def deep_research(topic: str) -> str:
        """Run multi-step search and synthesis on a topic and return a structured report."""
        report = research_agent.run(topic)
        return report.summary

    @tool(tier=1, group="memory", timeout=5.0)
    def record_feedback(rating: int, note: str, turn_id: int = 0) -> str:
        """Record user feedback/correction (rating -1..5) for Beyond's self-learning hints."""
        if feedback_store is None:
            return "Feedback store is not configured."
        entry = feedback_store.record(rating=rating, note=note, turn_id=turn_id)
        return f"Recorded feedback #{entry.entry_id} (rating={entry.rating})."

    @tool(tier=1, group="system", timeout=30.0)
    def delegate_agent(agent_name: str, task: str) -> str:
        """Delegate a specialized subtask to a registered A2A agent (e.g. 'research')."""
        return a2a.delegate(agent_name, task)

    return (deep_research, record_feedback, delegate_agent)
