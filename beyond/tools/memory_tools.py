"""Ollama-compatible long-term memory tool wrappers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from beyond.tools.meta import tool

if TYPE_CHECKING:
    from beyond.memory import MemoryStore

__all__ = ["make_memory_tools"]


def make_memory_tools(
    store: MemoryStore,
) -> tuple[Callable[[str, str], str], Callable[[str, int], str], Callable[[str], str]]:
    """Create Ollama-compatible (remember, recall, forget) tool functions for a MemoryStore."""

    @tool(tier=1, group="memory", timeout=10.0)
    def remember(fact: str, category: str = "general") -> str:
        """Save a fact about the user to long-term memory.

        Args:
            fact: A short, clear fact, for example "The user's favourite editor is VS Code".
            category: Optional category label such as "preference", "work", or "general".
        """
        try:
            return store.remember(fact, category=category)
        except ValueError as exc:
            return f"Could not save memory: {exc}"

    @tool(tier=0, group="memory", timeout=10.0)
    def recall(query: str, limit: int = 5) -> str:
        """Search long-term memory for facts relevant to a query.

        Args:
            query: Topic, entity, or question to look up in memory.
            limit: Maximum number of memories to return.
        """
        matches = store.recall(query, limit=limit)
        if not matches:
            return "No memories found."
        return "\n".join(
            f"[{item['id']}] ({item['category']}) {item['fact']}"
            for item in matches
        )

    @tool(tier=1, group="memory", timeout=10.0)
    def forget(query_or_id: str) -> str:
        """Remove a stored memory by its numeric ID or a matching description.

        Args:
            query_or_id: Numeric memory ID (e.g. "3") or text describing the memory to remove.
        """
        return store.forget(query_or_id)

    return remember, recall, forget
