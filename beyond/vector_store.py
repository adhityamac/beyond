"""Shared internal SQLite WAL + vector embedding utilities for MemoryStore and KnowledgeBase."""

from __future__ import annotations

import logging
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

from beyond.ports import Embedder

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for keyword-overlap fallback."""
    return set(_TOKEN_RE.findall(text.lower()))


def normalize_vector(vec: Sequence[float] | np.ndarray) -> np.ndarray | None:
    """Convert a sequence to a unit-normalized 1-D float32 vector, or None if invalid."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return None
    return (arr / norm).astype(np.float32, copy=False)


def decode_embedding(blob: bytes) -> np.ndarray | None:
    """Decode a float32 SQLite BLOB into a 1-D numpy array, or None if empty/corrupt."""
    if not blob or len(blob) % 4 != 0:
        return None
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr


def open_wal_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with ``sqlite3.Row`` factory and WAL mode for file DBs."""
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    if str(db_path) != ":memory:":
        conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def close_wal_sqlite(
    conn: sqlite3.Connection,
    db_path: Path,
    *,
    checkpoint_wal: bool = True,
) -> None:
    """Optionally checkpoint WAL and close a SQLite connection."""
    try:
        if checkpoint_wal and str(db_path) != ":memory:":
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    except sqlite3.Error as exc:
        logger.warning("WAL checkpoint on close failed: %s", exc)
    finally:
        conn.close()


def backup_sqlite(
    conn: sqlite3.Connection,
    db_path: Path,
    lock: threading.RLock,
    ensure_open: Callable[[], None],
    backup_dir: Path | None = None,
    keep: int = 7,
) -> Path:
    """Create a consistent SQLite backup and prune older backups beyond ``keep``."""
    if keep < 1:
        raise ValueError("'keep' must be at least 1.")

    target_dir = Path(backup_dir) if backup_dir is not None else db_path.parent / "backups"
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = db_path.stem if str(db_path) != ":memory:" else "memory"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    backup_path = target_dir / f"{stem}_{timestamp}.db"
    counter = 1
    while backup_path.exists():
        backup_path = target_dir / f"{stem}_{timestamp}_{counter}.db"
        counter += 1

    with lock:
        ensure_open()
        dst_conn = sqlite3.connect(str(backup_path))
        try:
            with dst_conn:
                conn.backup(dst_conn)
        finally:
            dst_conn.close()

    backups = sorted(
        (p for p in target_dir.glob("*.db") if p.is_file()),
        key=lambda p: (p.stat().st_mtime_ns, p.name),
        reverse=True,
    )
    for old_backup in backups[keep:]:
        old_backup.unlink(missing_ok=True)

    return backup_path


def make_embed_callable(
    *,
    embedder: Embedder | None = None,
    embed_fn: Callable[[str], Sequence[float]] | None = None,
    embed_model: str = "qwen3-embedding:0.6b",
) -> Callable[[str], Sequence[float]]:
    """Resolve a single-text embedding callable from ``ports.Embedder``, ``embed_fn``, or Ollama."""
    if embedder is not None:

        def _via_embedder(text: str) -> Sequence[float]:
            vectors = embedder.embed([text])
            if not vectors:
                raise ValueError("Embedder returned no vectors.")
            return vectors[0]

        return _via_embedder

    if embed_fn is not None:
        return embed_fn

    def _via_ollama(text: str) -> Sequence[float]:
        response = ollama.embed(
            model=embed_model,
            input=text,
            keep_alive="1m",
            options={"num_gpu": 0},
        )
        raw = (
            response.get("embeddings")
            if isinstance(response, dict)
            else getattr(response, "embeddings", None)
        )
        if not raw:
            raise ValueError("Empty or invalid embedding vector returned by Ollama.")
        return raw[0]

    return _via_ollama


def safe_embed(
    embed_call: Callable[[str], Sequence[float]],
    text: str,
    *,
    fallback_label: str = "keyword/recency",
) -> tuple[np.ndarray | None, bytes]:
    """Embed text gracefully, returning ``(None, b'')`` if embedding fails."""
    try:
        raw = embed_call(text)
    except (
        httpx.TimeoutException,
        httpx.ConnectError,
        ConnectionError,
        ollama.ResponseError,
    ) as exc:
        logger.warning(
            "Embedding timed out or failed; falling back to %s: %s",
            fallback_label,
            exc,
        )
        return None, b""
    except Exception as exc:
        logger.warning("Embedding failed; falling back to empty blob: %s", exc)
        return None, b""

    normed = normalize_vector(raw)
    if normed is None:
        logger.warning("Embedding vector was empty or zero-norm; storing empty blob.")
        return None, b""
    return normed, normed.tobytes()


def score_row(
    query_vec: np.ndarray | None,
    query_tokens: set[str],
    row_blob: bytes,
    row_text: str,
    *,
    fallback_bonus: float = 0.0,
) -> float:
    """Score a row by cosine similarity when embeddings match, else token overlap + bonus."""
    r_vec = decode_embedding(row_blob)
    if query_vec is not None and r_vec is not None and r_vec.shape == query_vec.shape:
        return float(np.dot(query_vec, r_vec))
    text_tokens = tokenize(row_text)
    overlap = (len(query_tokens & text_tokens) / len(query_tokens)) if query_tokens else 0.0
    return float(overlap + fallback_bonus)


def rank_rows(
    rows: Sequence[sqlite3.Row],
    query: str,
    query_vec: np.ndarray | None,
    *,
    text_col: str,
    limit: int,
    recency_col: str | None = None,
    substr_bonus: float = 0.0,
    build_item: Callable[[sqlite3.Row, float], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rank SQLite rows by cosine similarity or token-overlap fallback."""
    total = len(rows)
    q_tokens = tokenize(query)
    q_lower = query.lower()
    scored: list[tuple[Any, dict[str, Any]]] = []

    for idx, row in enumerate(rows):
        text = row[text_col]
        bonus = 0.0
        if recency_col is not None:
            bonus += 0.01 * ((total - idx) / total)
        if substr_bonus and q_lower in text.lower():
            bonus += substr_bonus
        score = score_row(
            query_vec,
            q_tokens,
            row["embedding"],
            text,
            fallback_bonus=bonus,
        )
        sort_key = (
            (score, str(row[recency_col]), int(row["id"]))
            if recency_col is not None
            else (score, -int(row["id"]))
        )
        scored.append((sort_key, build_item(row, score)))

    scored.sort(key=lambda entry: entry[0], reverse=True)
    return [entry[1] for entry in scored[:limit]]
