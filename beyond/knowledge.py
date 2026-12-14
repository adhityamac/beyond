"""Local Personal Brain knowledge base & cross-session recall backed by SQLite."""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import ollama  # noqa: F401 - retained for backwards-compatible monkeypatching in tests

from beyond.knowledge_indexer import chunk_text, index_folder_candidates
from beyond.ports import Embedder
from beyond.safety.redact import redact_text
from beyond.vector_store import (
    close_wal_sqlite,
    make_embed_callable,
    open_wal_sqlite,
    rank_rows,
    safe_embed,
    utc_now,
)

logger = logging.getLogger(__name__)
_EMBED_CLIENT: Any = None  # retained for test monkeypatching backwards-compatibility

__all__ = ["KnowledgeBase", "chunk_text"]


def _chunk_row_to_dict(row: sqlite3.Row, score: float) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "file_path": row["file_path"],
        "chunk_idx": int(row["chunk_idx"]),
        "mtime": float(row["mtime"]),
        "content": row["content"],
        "score": score,
    }


def _session_row_to_dict(row: sqlite3.Row, score: float = 0.0) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "summary": row["summary"],
        "turns_count": int(row["turns_count"]),
        "created_at": row["created_at"],
        "score": score,
    }


class KnowledgeBase:
    """Thread-safe SQLite knowledge base for local document chunks and session summaries."""

    def __init__(
        self,
        db_path: Path,
        embed_model: str = "qwen3-embedding:0.6b",
        embed_fn: Callable[[str], Sequence[float]] | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.embed_model = embed_model
        self._embed_fn = make_embed_callable(
            embedder=embedder,
            embed_fn=embed_fn,
            embed_model=embed_model,
        )
        self._lock = threading.RLock()
        self._closed = False
        self._bg_stop_event: threading.Event | None = None
        self._bg_thread: threading.Thread | None = None
        self._conn = open_wal_sqlite(self.db_path)

        with self._lock:
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS doc_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL,
                chunk_idx INTEGER NOT NULL,
                mtime REAL NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_doc_chunks_file_path
            ON doc_chunks(file_path)
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                summary TEXT NOT NULL,
                turns_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
            """
        )
        self._conn.commit()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("KnowledgeBase is closed.")

    def _safe_embed(self, text: str) -> tuple[np.ndarray | None, bytes]:
        return safe_embed(self._embed_fn, text, fallback_label="keyword/FTS search")

    def index_folders(
        self,
        folders: Sequence[Path],
        force: bool = False,
        extensions: tuple[str, ...] = (".md", ".txt", ".py", ".json", ".toml"),
        max_file_bytes: int = 512_000,
    ) -> dict[str, int]:
        """Recursively index matching files in ``folders``, skipping unchanged files by mtime."""
        return index_folder_candidates(
            self._conn,
            self._lock,
            self._ensure_open,
            lambda chunk: self._safe_embed(chunk)[1],
            folders,
            force=force,
            extensions=extensions,
            max_file_bytes=max_file_bytes,
        )

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Search indexed document chunks using cosine similarity with keyword fallback."""
        if limit <= 0:
            return []

        clean_query = (query or "").strip()
        if not clean_query:
            return []

        q_vec = self._safe_embed(clean_query)[0]

        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT id, file_path, chunk_idx, mtime, content, embedding
                FROM doc_chunks
                ORDER BY id ASC
                """
            ).fetchall()

        if not rows:
            return []

        return rank_rows(
            rows,
            clean_query,
            q_vec,
            text_col="content",
            limit=limit,
            substr_bonus=0.1,
            build_item=_chunk_row_to_dict,
        )

    def save_session_summary(
        self, summary: str, turns_count: int = 0, *, embed: bool = True
    ) -> int:
        """Persist a conversation session summary and return its ID."""
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("'summary' must be a non-empty string.")

        clean_summary = redact_text(summary.strip())
        created_at = utc_now()
        _, blob = self._safe_embed(clean_summary) if embed else (None, b"")

        with self._lock:
            self._ensure_open()
            cursor = self._conn.execute(
                """
                INSERT INTO sessions (summary, turns_count, created_at, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (clean_summary, int(turns_count), created_at, blob),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def recall_sessions(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        """Recall past session summaries ranked by cosine similarity or keyword/recency."""
        if limit <= 0:
            return []

        clean_query = (query or "").strip()
        q_vec = self._safe_embed(clean_query)[0] if clean_query else None

        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT id, summary, turns_count, created_at, embedding
                FROM sessions
                ORDER BY created_at DESC, id DESC
                """
            ).fetchall()

        if not rows:
            return []
        if not clean_query:
            return [_session_row_to_dict(row, 0.0) for row in rows[:limit]]

        return rank_rows(
            rows,
            clean_query,
            q_vec,
            text_col="summary",
            limit=limit,
            recency_col="created_at",
            build_item=_session_row_to_dict,
        )

    def start_background_index(
        self, dirs: Sequence[Path], interval_s: float = 300.0
    ) -> None:
        """Start a daemon thread that indexes ``dirs`` immediately and every ``interval_s``."""
        if interval_s <= 0:
            raise ValueError("interval_s must be positive.")

        self.stop_background_index(timeout=1.0)
        target_dirs = tuple(Path(d) for d in dirs)

        with self._lock:
            self._ensure_open()
            stop_event = threading.Event()

            def _run() -> None:
                while not stop_event.is_set():
                    try:
                        self.index_folders(target_dirs)
                    except RuntimeError:
                        if self._closed or stop_event.is_set():
                            break
                        logger.warning("Background knowledge indexing failed.", exc_info=True)
                    except Exception as exc:
                        if stop_event.is_set():
                            break
                        logger.warning("Background knowledge indexing failed: %s", exc)
                    if stop_event.wait(timeout=interval_s):
                        break

            thread = threading.Thread(
                target=_run,
                name="beyond-kb-indexer",
                daemon=True,
            )
            self._bg_stop_event = stop_event
            self._bg_thread = thread
            thread.start()

    def stop_background_index(self, timeout: float = 1.0) -> None:
        """Signal the background indexer to stop and join it up to ``timeout`` seconds."""
        with self._lock:
            stop_event = self._bg_stop_event
            thread = self._bg_thread
            self._bg_stop_event = None
            self._bg_thread = None
            if stop_event is not None:
                stop_event.set()

        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)

    def close(self) -> None:
        """Stop background indexing and close the underlying SQLite database connection."""
        self.stop_background_index(timeout=0.2)
        with self._lock:
            if not self._closed:
                close_wal_sqlite(self._conn, self.db_path, checkpoint_wal=False)
                self._closed = True

    def __enter__(self) -> KnowledgeBase:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
