"""Persistent semantic long-term memory backed by SQLite and vector embeddings."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Mapping, Sequence

from pathlib import Path
from typing import Any

import numpy as np
import ollama  # noqa: F401 - retained for backwards-compatible monkeypatching in tests

from beyond.memory_helpers import (
    fetch_recent_audit,
    find_duplicate_memory_id,
    init_memory_schema,
    insert_audit_row,
    migrate_legacy_json,
    select_forget_candidate,
    select_top_relevant,
)
from beyond.ports import Embedder
from beyond.safety.redact import redact_text, sanitize_args, scrub_secrets
from beyond.vector_store import (
    backup_sqlite,
    close_wal_sqlite,
    make_embed_callable,
    open_wal_sqlite,
    rank_rows,
    safe_embed,
    tokenize,
    utc_now,
)


def _memory_row_to_dict(row: sqlite3.Row, score: float = 0.0) -> dict[str, Any]:
    """Convert a ``memories`` SQLite row into a public dictionary."""
    return {
        "id": int(row["id"]),
        "fact": row["fact"],
        "category": row["category"],
        "score": score,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


class MemoryStore:
    """Thread-safe SQLite memory store with vector deduplication and semantic recall."""

    def __init__(
        self,
        db_path: Path,
        legacy_json_path: Path | None = None,
        embed_model: str = "qwen3-embedding:0.6b",
        dedup_threshold: float = 0.90,
        embed_fn: Callable[[str], Sequence[float]] | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.legacy_json_path = Path(legacy_json_path) if legacy_json_path is not None else None
        self.embed_model = embed_model
        self.dedup_threshold = float(dedup_threshold)
        self._embed_fn = make_embed_callable(
            embedder=embedder,
            embed_fn=embed_fn,
            embed_model=embed_model,
        )
        self._lock = threading.RLock()
        self._closed = False
        self._conn = open_wal_sqlite(self.db_path)

        with self._lock:
            init_memory_schema(self._conn)
            migrate_legacy_json(self.legacy_json_path, self._conn, self.remember)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MemoryStore is closed.")

    def _safe_embed(self, text: str) -> tuple[np.ndarray | None, bytes]:
        return safe_embed(self._embed_fn, text, fallback_label="keyword/recency")

    def remember(self, fact: str, category: str = "general") -> str:
        """Save a new fact or update a semantically duplicate existing memory."""
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("'fact' must be a non-empty string.")

        clean_fact = redact_text(fact.strip())
        clean_category = (category or "general").strip() or "general"
        vec, blob = self._safe_embed(clean_fact)

        with self._lock:
            self._ensure_open()
            now = utc_now()

            if vec is not None:
                best_id = find_duplicate_memory_id(self._conn, vec, self.dedup_threshold)
                if best_id is not None:
                    self._conn.execute(
                        """
                        UPDATE memories
                        SET fact = ?, category = ?, embedding = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (clean_fact, clean_category, blob, now, best_id),
                    )
                    self._conn.commit()
                    return "Updated existing memory."

            self._conn.execute(
                """
                INSERT INTO memories (fact, category, embedding, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_fact, clean_category, blob, now, now),
            )
            self._conn.commit()
            return "Saved."

    def recall(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Return up to ``limit`` memories ranked by semantic similarity or keyword/recency fallback."""
        if limit <= 0:
            return []

        clean_query = (query or "").strip()
        q_vec = self._safe_embed(clean_query)[0] if clean_query else None

        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT id, fact, category, embedding, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC, id DESC
                """
            ).fetchall()

        if not rows:
            return []
        if not clean_query:
            return [_memory_row_to_dict(row, 0.0) for row in rows[:limit]]

        return rank_rows(
            rows,
            clean_query,
            q_vec,
            text_col="fact",
            limit=limit,
            recency_col="updated_at",
            build_item=_memory_row_to_dict,
        )

    def top_relevant(self, query: str, k: int = 6) -> list[str]:
        """Return up to ``k`` distinct facts combining top semantic matches and recent facts."""
        return select_top_relevant(self.list_all, self.recall, query, k)

    def list_all(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return up to ``limit`` memories ordered from newest to oldest."""
        if limit <= 0:
            return []

        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT id, fact, category, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "id": int(row["id"]),
                "fact": row["fact"],
                "category": row["category"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def forget(self, query_or_id: str) -> str:
        """Delete a memory by exact numeric ID or best matching description."""
        if not isinstance(query_or_id, str) or not query_or_id.strip():
            return "No matching memory found."

        target = query_or_id.strip()
        if target.isdigit():
            with self._lock:
                self._ensure_open()
                row = self._conn.execute(
                    "SELECT id, fact FROM memories WHERE id = ?",
                    (int(target),),
                ).fetchone()
                if row is None:
                    return "No matching memory found."
                self._conn.execute("DELETE FROM memories WHERE id = ?", (row["id"],))
                self._conn.commit()
                return f"Forgot: {row['fact']}"

        q_vec = self._safe_embed(target)[0]
        target_lower = target.lower()
        q_tokens = tokenize(target)

        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT id, fact, embedding, updated_at
                FROM memories
                ORDER BY updated_at DESC, id DESC
                """
            ).fetchall()

            if not rows:
                return "No matching memory found."

            chosen = select_forget_candidate(rows, target_lower, q_vec, q_tokens)
            if chosen is None:
                return "No matching memory found."

            self._conn.execute("DELETE FROM memories WHERE id = ?", (chosen["id"],))
            self._conn.commit()
            return f"Forgot: {chosen['fact']}"

    def backup(self, backup_dir: Path | None = None, keep: int = 7) -> Path:
        """Create a consistent SQLite backup and prune older backups beyond ``keep``."""
        return backup_sqlite(
            self._conn,
            self.db_path,
            self._lock,
            self._ensure_open,
            backup_dir=backup_dir,
            keep=keep,
        )

    def log_audit(
        self,
        *,
        tool: str,
        args: Mapping[str, Any] | None = None,
        tier: str,
        decision: str,
        reason: str = "",
        result_summary: str = "",
    ) -> int:
        """Record a tool execution or decision in the ``audit`` table with secrets scrubbed."""
        with self._lock:
            self._ensure_open()
            return insert_audit_row(
                self._conn,
                tool=tool,
                args=args,
                tier=tier,
                decision=decision,
                reason=reason,
                result_summary=result_summary,
            )

    def recent_audit(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent rows from ``audit``, newest first."""
        if limit <= 0:
            return []
        with self._lock:
            self._ensure_open()
            return fetch_recent_audit(self._conn, limit)

    def log_audit(
        self,
        *,
        tool: str,
        args: Mapping[str, Any] | None = None,
        tier: str,
        decision: str,
        reason: str = "",
        result_summary: str = "",
    ) -> int:
        """Record a tool execution or decision in the ``audit`` table with secrets scrubbed."""
        ts = _utc_now()
        args_json = sanitize_args(args)
        clean_reason = scrub_secrets(str(reason or ""))[:500]
        clean_summary = scrub_secrets(str(result_summary or ""))[:500]

        with self._lock:
            self._ensure_open()
            cursor = self._conn.execute(
                """
                INSERT INTO audit (
                    ts, tool, args_json, tier, decision, reason, result_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    str(tool),
                    args_json,
                    str(tier),
                    str(decision),
                    clean_reason,
                    clean_summary,
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def recent_audit(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent rows from ``audit``, newest first."""
        if limit <= 0:
            return []
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT id, ts, tool, args_json, tier, decision, reason, result_summary
                FROM audit
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(row) for row in rows]

    def close(self) -> None:
        """Checkpoint WAL and close the underlying SQLite database connection."""
        with self._lock:
            if not self._closed:
                close_wal_sqlite(self._conn, self.db_path, checkpoint_wal=True)
                self._closed = True

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


from beyond.tools.memory_tools import make_memory_tools  # noqa: E402, F401
