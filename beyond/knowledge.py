"""Local Personal Brain knowledge base & cross-session recall backed by SQLite."""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import ollama

from beyond.safety.redact import redact_text

_DEFAULT_OLLAMA_EMBED = ollama.embed
_EMBED_TIMEOUT_S = 5.0
_EMBED_CLIENT: ollama.Client | None = None


def _get_embed_client() -> ollama.Client:
    """Return a shared Ollama client configured with the embedding timeout."""
    global _EMBED_CLIENT
    if _EMBED_CLIENT is None:
        _EMBED_CLIENT = ollama.Client(timeout=_EMBED_TIMEOUT_S)
    return _EMBED_CLIENT

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SKIP_DIR_NAMES = frozenset({"venv", "__pycache__", "node_modules"})


def _utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for keyword-overlap fallback."""
    return set(_TOKEN_RE.findall(text.lower()))


def _normalize_vector(vec: Sequence[float] | np.ndarray) -> np.ndarray | None:
    """Convert a sequence to a unit-normalized 1-D float32 vector, or None if invalid."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return None
    return (arr / norm).astype(np.float32, copy=False)


def _decode_embedding(blob: bytes) -> np.ndarray | None:
    """Decode a float32 SQLite BLOB into a 1-D numpy array, or None if empty/corrupt."""
    if not blob or len(blob) % 4 != 0:
        return None
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping character chunks.

    Args:
        text: Input text to split.
        chunk_size: Maximum character length of each chunk (must be > 0).
        overlap: Number of overlapping characters between consecutive chunks
            (must be >= 0 and < chunk_size).

    Returns:
        List of non-empty stripped text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0:
        raise ValueError("overlap must be non-negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    if not text or not text.strip():
        return []

    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = start + chunk_size
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start += step

    return chunks


class KnowledgeBase:
    """Thread-safe SQLite knowledge base for local document chunks and session summaries."""

    def __init__(
        self,
        db_path: Path,
        embed_model: str = "qwen3-embedding:0.6b",
        embed_fn: Callable[[str], Sequence[float]] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.embed_model = embed_model
        self._embed_fn: Callable[[str], Sequence[float]] = (
            embed_fn if embed_fn is not None else self._default_embed
        )
        self._lock = threading.RLock()
        self._closed = False
        self._bg_stop_event: threading.Event | None = None
        self._bg_thread: threading.Thread | None = None

        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

        with self._lock:
            self._init_schema()

    def _init_schema(self) -> None:
        if str(self.db_path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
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

    def _default_embed(self, text: str) -> Sequence[float]:
        """Compute a unit-normalized float32 embedding using Ollama."""
        embed_call = (
            ollama.embed
            if ollama.embed is not _DEFAULT_OLLAMA_EMBED
            else _get_embed_client().embed
        )
        response = embed_call(
            model=self.embed_model,
            input=text,
            keep_alive="1m",
            options={"num_gpu": 0},
        )
        raw = response.embeddings[0]
        normed = _normalize_vector(raw)
        if normed is None:
            raise ValueError("Empty or invalid embedding vector returned by Ollama.")
        return normed

    def _safe_embed(self, text: str) -> tuple[np.ndarray | None, bytes]:
        """Embed text gracefully, returning (None, b'') if embedding fails."""
        try:
            raw = self._embed_fn(text)
        except (
            httpx.TimeoutException,
            httpx.ConnectError,
            ConnectionError,
            ollama.ResponseError,
        ) as exc:
            logger.warning(
                "Embedding timed out or failed; falling back to keyword/FTS search: %s",
                exc,
            )
            return None, b""
        except Exception as exc:
            logger.warning("Embedding failed; falling back to empty blob: %s", exc)
            return None, b""

        normed = _normalize_vector(raw)
        if normed is None:
            logger.warning("Embedding vector was empty or zero-norm; storing empty blob.")
            return None, b""
        return normed, normed.tobytes()

    def index_folders(
        self,
        folders: Sequence[Path],
        force: bool = False,
        extensions: tuple[str, ...] = (".md", ".txt", ".py", ".json", ".toml"),
        max_file_bytes: int = 512_000,
    ) -> dict[str, int]:
        """Recursively index matching files in `folders`, skipping unchanged files by mtime.

        Skips hidden directories (starting with '.'), ``venv``, ``__pycache__``,
        and ``.git``. Removes chunks for deleted or reindexed files.
        """
        norm_exts = {
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in extensions
        }
        resolved_folders = [Path(f).resolve() for f in folders]

        candidate_files: list[tuple[str, float]] = []
        seen_paths: set[str] = set()

        for folder in resolved_folders:
            if not folder.is_dir():
                continue
            for root, dirnames, filenames in os.walk(folder):
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not d.startswith(".") and d not in _SKIP_DIR_NAMES
                ]
                for filename in filenames:
                    if filename.startswith("."):
                        continue
                    file_path = Path(root) / filename
                    if file_path.suffix.lower() not in norm_exts:
                        continue
                    try:
                        stat = file_path.stat()
                    except OSError:
                        continue
                    if stat.st_size > max_file_bytes:
                        continue
                    resolved_str = str(file_path.resolve())
                    if resolved_str not in seen_paths:
                        seen_paths.add(resolved_str)
                        candidate_files.append((resolved_str, float(stat.st_mtime)))

        with self._lock:
            self._ensure_open()
            existing_rows = self._conn.execute(
                "SELECT file_path, MAX(mtime) AS mtime FROM doc_chunks GROUP BY file_path"
            ).fetchall()
            existing_mtimes: dict[str, float] = {
                str(row["file_path"]): float(row["mtime"]) for row in existing_rows
            }

            # Remove chunks for files under the scanned folders that no longer exist
            # or are no longer eligible.
            for db_path_str in list(existing_mtimes.keys()):
                if db_path_str in seen_paths:
                    continue
                db_file = Path(db_path_str)
                if any(db_file.is_relative_to(folder) for folder in resolved_folders):
                    self._conn.execute(
                        "DELETE FROM doc_chunks WHERE file_path = ?",
                        (db_path_str,),
                    )

            indexed_files = 0
            skipped_files = 0

        for file_str, mtime in candidate_files:
            prev_mtime = existing_mtimes.get(file_str)
            if not force and prev_mtime is not None and abs(prev_mtime - mtime) < 1e-6:
                skipped_files += 1
                continue

            try:
                content = Path(file_str).read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                logger.warning("Failed to read %s: %s", file_str, exc)
                continue

            chunks = chunk_text(redact_text(content))
            embedded_chunks = [
                (idx, chunk, self._safe_embed(chunk)[1])
                for idx, chunk in enumerate(chunks)
            ]

            with self._lock:
                self._ensure_open()
                self._conn.execute(
                    "DELETE FROM doc_chunks WHERE file_path = ?",
                    (file_str,),
                )
                for idx, chunk, blob in embedded_chunks:
                    self._conn.execute(
                        """
                        INSERT INTO doc_chunks (file_path, chunk_idx, mtime, content, embedding)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (file_str, idx, mtime, chunk, blob),
                    )
                self._conn.commit()
            indexed_files += 1

        with self._lock:
            self._ensure_open()
            self._conn.commit()
            total_chunks = int(
                self._conn.execute("SELECT COUNT(*) FROM doc_chunks").fetchone()[0]
            )

        return {
            "indexed_files": indexed_files,
            "skipped_files": skipped_files,
            "total_chunks": total_chunks,
        }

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

        q_tokens = _tokenize(clean_query)
        q_lower = clean_query.lower()
        scored: list[tuple[float, int, dict[str, Any]]] = []

        for row in rows:
            r_vec = _decode_embedding(row["embedding"])
            if q_vec is not None and r_vec is not None and r_vec.shape == q_vec.shape:
                score = float(np.dot(q_vec, r_vec))
            else:
                c_tokens = _tokenize(row["content"])
                overlap = (len(q_tokens & c_tokens) / len(q_tokens)) if q_tokens else 0.0
                substr_bonus = 0.1 if q_lower in row["content"].lower() else 0.0
                score = float(overlap + substr_bonus)

            item = {
                "id": int(row["id"]),
                "file_path": row["file_path"],
                "chunk_idx": int(row["chunk_idx"]),
                "mtime": float(row["mtime"]),
                "content": row["content"],
                "score": score,
            }
            scored.append((score, -int(row["id"]), item))

        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [entry[2] for entry in scored[:limit]]

    def save_session_summary(
        self, summary: str, turns_count: int = 0, *, embed: bool = True
    ) -> int:
        """Persist a conversation session summary and return its ID."""
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("'summary' must be a non-empty string.")

        clean_summary = redact_text(summary.strip())
        created_at = _utc_now()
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
            return [
                {
                    "id": int(row["id"]),
                    "summary": row["summary"],
                    "turns_count": int(row["turns_count"]),
                    "created_at": row["created_at"],
                    "score": 0.0,
                }
                for row in rows[:limit]
            ]

        q_tokens = _tokenize(clean_query)
        total = len(rows)
        scored: list[tuple[float, str, int, dict[str, Any]]] = []

        for idx, row in enumerate(rows):
            r_vec = _decode_embedding(row["embedding"])
            if q_vec is not None and r_vec is not None and r_vec.shape == q_vec.shape:
                score = float(np.dot(q_vec, r_vec))
            else:
                s_tokens = _tokenize(row["summary"])
                overlap = (len(q_tokens & s_tokens) / len(q_tokens)) if q_tokens else 0.0
                recency_bonus = 0.01 * ((total - idx) / total)
                score = float(overlap + recency_bonus)

            item = {
                "id": int(row["id"]),
                "summary": row["summary"],
                "turns_count": int(row["turns_count"]),
                "created_at": row["created_at"],
                "score": score,
            }
            scored.append((score, str(row["created_at"]), int(row["id"]), item))

        scored.sort(key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True)
        return [entry[3] for entry in scored[:limit]]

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
                self._conn.close()
                self._closed = True

    def __enter__(self) -> KnowledgeBase:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
