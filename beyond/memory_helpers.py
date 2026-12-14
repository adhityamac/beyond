"""Internal schema, migration, forget-ranking, and audit helpers for MemoryStore."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from beyond.safety.audit import sanitize_args, scrub_secrets
from beyond.vector_store import decode_embedding, tokenize, utc_now

logger = logging.getLogger(__name__)

_FORGET_SEMANTIC_THRESHOLD = 0.60
_FORGET_TOKEN_OVERLAP_THRESHOLD = 0.5


def init_memory_schema(conn: sqlite3.Connection) -> None:
    """Initialize and migrate ``memories`` and ``audit`` SQLite tables transactionally."""
    version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
    if version < 1:
        try:
            conn.execute("BEGIN;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("PRAGMA user_version = 1;")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        version = 1

    if version < 2:
        try:
            conn.execute("BEGIN;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    result_summary TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute("PRAGMA user_version = 2;")
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def migrate_legacy_json(
    legacy_json_path: Path | None,
    conn: sqlite3.Connection,
    remember_fn: Callable[[str], str],
) -> None:
    """Import facts from legacy ``memory.json`` if the ``memories`` table is empty."""
    if legacy_json_path is None or not legacy_json_path.is_file():
        return

    count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    if count > 0:
        return

    try:
        data = json.loads(legacy_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read legacy memory JSON %s: %s", legacy_json_path, exc)
        return

    if not isinstance(data, list):
        logger.warning("Legacy memory JSON %s is not a list; skipping migration.", legacy_json_path)
        return

    for item in data:
        if isinstance(item, str) and item.strip():
            remember_fn(item.strip())


def select_forget_candidate(
    rows: list[sqlite3.Row],
    target_lower: str,
    q_vec: np.ndarray | None,
    q_tokens: set[str],
) -> sqlite3.Row | None:
    """Pick the best memory row to delete by substring, semantic similarity, or token overlap."""
    substr_matches = [row for row in rows if target_lower in row["fact"].lower()]
    if substr_matches:

        def _substr_rank(row: sqlite3.Row) -> tuple[int, float, str, int]:
            exact = int(row["fact"].strip().lower() == target_lower)
            r_vec = decode_embedding(row["embedding"])
            sim = (
                float(np.dot(q_vec, r_vec))
                if q_vec is not None and r_vec is not None and r_vec.shape == q_vec.shape
                else 0.0
            )
            return (exact, sim, str(row["updated_at"]), int(row["id"]))

        return max(substr_matches, key=_substr_rank)

    if q_vec is not None:
        best_row: sqlite3.Row | None = None
        best_sim = -1.0
        for row in rows:
            r_vec = decode_embedding(row["embedding"])
            if r_vec is not None and r_vec.shape == q_vec.shape:
                sim = float(np.dot(q_vec, r_vec))
                if sim > best_sim:
                    best_sim = sim
                    best_row = row
        if best_row is not None and best_sim >= _FORGET_SEMANTIC_THRESHOLD:
            return best_row

    if q_tokens:
        best_tok_row: sqlite3.Row | None = None
        best_overlap = 0.0
        for row in rows:
            f_tokens = tokenize(row["fact"])
            overlap = len(q_tokens & f_tokens) / len(q_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_tok_row = row
        if best_tok_row is not None and best_overlap >= _FORGET_TOKEN_OVERLAP_THRESHOLD:
            return best_tok_row

    return None


def find_duplicate_memory_id(
    conn: sqlite3.Connection,
    vec: np.ndarray,
    threshold: float,
) -> int | None:
    """Return the ID of the closest memory with cosine similarity >= ``threshold``, or None."""
    rows = conn.execute(
        "SELECT id, embedding FROM memories WHERE length(embedding) > 0"
    ).fetchall()
    best_id: int | None = None
    best_sim = -1.0
    for row in rows:
        stored_vec = decode_embedding(row["embedding"])
        if stored_vec is not None and stored_vec.shape == vec.shape:
            sim = float(np.dot(vec, stored_vec))
            if sim > best_sim:
                best_sim = sim
                best_id = int(row["id"])
    if best_id is not None and best_sim >= threshold:
        return best_id
    return None


def select_top_relevant(
    list_all_fn: Callable[[int], list[dict[str, Any]]],
    recall_fn: Callable[[str, int], list[dict[str, Any]]],
    query: str,
    k: int,
) -> list[str]:
    """Return up to ``k`` distinct facts combining top semantic matches and recent facts."""
    if k <= 0:
        return []

    recent_check = list_all_fn(k + 1)
    if len(recent_check) <= k:
        return [item["fact"] for item in recent_check]

    results: list[str] = []
    seen: set[str] = set()

    def _add(fact: str) -> None:
        if fact not in seen and len(results) < k:
            seen.add(fact)
            results.append(fact)

    clean_query = (query or "").strip()
    if clean_query:
        semantic = recall_fn(clean_query, k)
        semantic_budget = max(1, (k + 1) // 2)
        for item in semantic[:semantic_budget]:
            _add(item["fact"])
        for item in list_all_fn(k):
            _add(item["fact"])
        for item in semantic[semantic_budget:]:
            _add(item["fact"])
    else:
        for item in list_all_fn(k):
            _add(item["fact"])

    return results


def insert_audit_row(
    conn: sqlite3.Connection,
    *,
    tool: str,
    args: Mapping[str, Any] | None,
    tier: str,
    decision: str,
    reason: str,
    result_summary: str,
) -> int:
    """Insert a scrubbed audit record and return its row ID."""
    ts = utc_now()
    args_json = sanitize_args(args)
    clean_reason = scrub_secrets(str(reason or ""))[:500]
    clean_summary = scrub_secrets(str(result_summary or ""))[:500]
    cursor = conn.execute(
        """
        INSERT INTO audit (
            ts, tool, args_json, tier, decision, reason, result_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (ts, str(tool), args_json, str(tier), str(decision), clean_reason, clean_summary),
    )
    conn.commit()
    return int(cursor.lastrowid)


def fetch_recent_audit(conn: sqlite3.Connection, limit: int) -> list[dict[str, Any]]:
    """Return up to ``limit`` most recent audit rows, newest first."""
    rows = conn.execute(
        """
        SELECT id, ts, tool, args_json, tier, decision, reason, result_summary
        FROM audit
        ORDER BY id DESC
        LIMIT ?
        """,
        (int(limit),),
    ).fetchall()
    return [dict(row) for row in rows]
