"""Persistent semantic long-term memory backed by SQLite and vector embeddings."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import ollama

from beyond.safety.redact import redact_text, sanitize_args, scrub_secrets
from beyond.tools.meta import tool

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
_FORGET_SEMANTIC_THRESHOLD = 0.60
_FORGET_TOKEN_OVERLAP_THRESHOLD = 0.5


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


class MemoryStore:
    """Thread-safe SQLite memory store with vector deduplication and semantic recall."""

    def __init__(
        self,
        db_path: Path,
        legacy_json_path: Path | None = None,
        embed_model: str = "qwen3-embedding:0.6b",
        dedup_threshold: float = 0.90,
        embed_fn: Callable[[str], Sequence[float]] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.legacy_json_path = Path(legacy_json_path) if legacy_json_path is not None else None
        self.embed_model = embed_model
        self.dedup_threshold = float(dedup_threshold)
        self._embed_fn: Callable[[str], Sequence[float]] = (
            embed_fn if embed_fn is not None else self._default_embed
        )
        self._lock = threading.RLock()
        self._closed = False

        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

        with self._lock:
            self._init_schema()
            self._migrate_legacy_json()

    def _init_schema(self) -> None:
        if str(self.db_path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        version = int(self._conn.execute("PRAGMA user_version;").fetchone()[0])
        if version < 1:
            try:
                self._conn.execute("BEGIN;")
                self._conn.execute(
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
                self._conn.execute("PRAGMA user_version = 1;")
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            version = 1

        if version < 2:
            try:
                self._conn.execute("BEGIN;")
                self._conn.execute(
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
                self._conn.execute("PRAGMA user_version = 2;")
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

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
                "Embedding timed out or failed; falling back to keyword/recency: %s",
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

    def _migrate_legacy_json(self) -> None:
        """Import facts from legacy memory.json if the database is empty."""
        if self.legacy_json_path is None or not self.legacy_json_path.is_file():
            return

        count = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        if count > 0:
            return

        try:
            data = json.loads(self.legacy_json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read legacy memory JSON %s: %s", self.legacy_json_path, exc)
            return

        if not isinstance(data, list):
            logger.warning("Legacy memory JSON %s is not a list; skipping migration.", self.legacy_json_path)
            return

        for item in data:
            if isinstance(item, str) and item.strip():
                self.remember(item.strip())

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MemoryStore is closed.")

    def remember(self, fact: str, category: str = "general") -> str:
        """Save a new fact or update a semantically duplicate existing memory."""
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("'fact' must be a non-empty string.")

        clean_fact = redact_text(fact.strip())
        clean_category = (category or "general").strip() or "general"
        vec, blob = self._safe_embed(clean_fact)

        with self._lock:
            self._ensure_open()
            now = _utc_now()

            if vec is not None:
                rows = self._conn.execute(
                    "SELECT id, embedding FROM memories WHERE length(embedding) > 0"
                ).fetchall()
                best_id: int | None = None
                best_sim = -1.0
                for row in rows:
                    stored_vec = _decode_embedding(row["embedding"])
                    if stored_vec is not None and stored_vec.shape == vec.shape:
                        sim = float(np.dot(vec, stored_vec))
                        if sim > best_sim:
                            best_sim = sim
                            best_id = int(row["id"])

                if best_id is not None and best_sim >= self.dedup_threshold:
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
        """Return up to `limit` memories ranked by semantic similarity or keyword/recency fallback."""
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
            return [
                {
                    "id": int(row["id"]),
                    "fact": row["fact"],
                    "category": row["category"],
                    "score": 0.0,
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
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
                f_tokens = _tokenize(row["fact"])
                overlap = (len(q_tokens & f_tokens) / len(q_tokens)) if q_tokens else 0.0
                recency_bonus = 0.01 * ((total - idx) / total)
                score = float(overlap + recency_bonus)

            item = {
                "id": int(row["id"]),
                "fact": row["fact"],
                "category": row["category"],
                "score": score,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            scored.append((score, str(row["updated_at"]), int(row["id"]), item))

        scored.sort(key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True)
        return [entry[3] for entry in scored[:limit]]

    def top_relevant(self, query: str, k: int = 6) -> list[str]:
        """Return up to `k` distinct facts combining top semantic matches and recent facts."""
        if k <= 0:
            return []

        recent_check = self.list_all(limit=k + 1)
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
            semantic = self.recall(clean_query, limit=k)
            semantic_budget = max(1, (k + 1) // 2)
            for item in semantic[:semantic_budget]:
                _add(item["fact"])
            for item in self.list_all(limit=k):
                _add(item["fact"])
            for item in semantic[semantic_budget:]:
                _add(item["fact"])
        else:
            for item in self.list_all(limit=k):
                _add(item["fact"])

        return results

    def list_all(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return up to `limit` memories ordered from newest to oldest."""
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
        q_tokens = _tokenize(target)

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

            chosen = self._select_forget_candidate(rows, target_lower, q_vec, q_tokens)
            if chosen is None:
                return "No matching memory found."

            self._conn.execute("DELETE FROM memories WHERE id = ?", (chosen["id"],))
            self._conn.commit()
            return f"Forgot: {chosen['fact']}"

    def _select_forget_candidate(
        self,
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
                r_vec = _decode_embedding(row["embedding"])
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
                r_vec = _decode_embedding(row["embedding"])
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
                f_tokens = _tokenize(row["fact"])
                overlap = len(q_tokens & f_tokens) / len(q_tokens)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_tok_row = row
            if best_tok_row is not None and best_overlap >= _FORGET_TOKEN_OVERLAP_THRESHOLD:
                return best_tok_row

        return None

    def backup(self, backup_dir: Path | None = None, keep: int = 7) -> Path:
        """Create a consistent SQLite backup and prune older backups beyond `keep`."""
        if keep < 1:
            raise ValueError("'keep' must be at least 1.")

        target_dir = Path(backup_dir) if backup_dir is not None else self.db_path.parent / "backups"
        target_dir.mkdir(parents=True, exist_ok=True)

        stem = self.db_path.stem if str(self.db_path) != ":memory:" else "memory"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        backup_path = target_dir / f"{stem}_{timestamp}.db"
        counter = 1
        while backup_path.exists():
            backup_path = target_dir / f"{stem}_{timestamp}_{counter}.db"
            counter += 1

        with self._lock:
            self._ensure_open()
            dst_conn = sqlite3.connect(str(backup_path))
            try:
                with dst_conn:
                    self._conn.backup(dst_conn)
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
                try:
                    if str(self.db_path) != ":memory:":
                        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.Error as exc:
                    logger.warning("WAL checkpoint on close failed: %s", exc)
                finally:
                    self._conn.close()
                    self._closed = True

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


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
