"""Ollama-compatible knowledge base and cross-session recall tool wrappers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Callable

from beyond.knowledge import KnowledgeBase
from beyond.tools.meta import tool

__all__ = ["make_knowledge_tools"]


def make_knowledge_tools(
    kb: KnowledgeBase,
    folders: Sequence[Path],
) -> tuple[Callable[[str, int], str], Callable[[bool], str], Callable[[str], str]]:
    """Create knowledge tool callables bound to a ``KnowledgeBase`` instance.

    Args:
        kb: Shared ``KnowledgeBase`` managing document chunks and session summaries.
        folders: Sequence of local directories to index when ``index_knowledge`` runs.

    Returns:
        Tuple of ``(search_notes, index_knowledge, recall_conversations)``.
    """

    @tool(tier=0, group="knowledge", timeout=30.0)
    def search_notes(query: str, limit: int = 5) -> str:
        """Search indexed local notes, docs, and code files for relevant passages.

        Args:
            query: Topic, question, or keywords to search for.
            limit: Maximum number of matching chunks to return.
        """
        matches = kb.search(query, limit=limit)
        if not matches:
            return "No matching notes or documents found."
        lines = [
            f"[{Path(m['file_path']).name}#{m['chunk_idx']}] ({m['file_path']}) {m['content']}"
            for m in matches
        ]
        return "\n".join(lines)

    @tool(tier=1, group="knowledge", timeout=30.0)
    def index_knowledge(force: bool = False) -> str:
        """Index or re-index local notes and project folders into the knowledge base.

        Args:
            force: If True, re-index all files even if their modification time is unchanged.
        """
        stats = kb.index_folders(folders, force=force)
        return (
            f"Indexed {stats['indexed_files']} file(s), "
            f"skipped {stats['skipped_files']} unchanged file(s). "
            f"Total chunks: {stats['total_chunks']}."
        )

    @tool(tier=0, group="knowledge", timeout=30.0)
    def recall_conversations(query: str) -> str:
        """Recall past conversation session summaries relevant to a query.

        Args:
            query: Topic or question to look up in past conversation summaries.
        """
        sessions = kb.recall_sessions(query, limit=3)
        if not sessions:
            return "No past conversation summaries found."
        lines = [
            f"[{s['created_at']} | {s['turns_count']} turns] {s['summary']}"
            for s in sessions
        ]
        return "\n".join(lines)

    return search_notes, index_knowledge, recall_conversations
