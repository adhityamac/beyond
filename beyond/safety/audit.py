"""SQLite WAL-backed audit logging for Beyond tool calls."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

__all__ = ["AuditLogger", "REDACTED_VALUE"]

REDACTED_VALUE = "[REDACTED]"
_SENSITIVE_KEYS = frozenset({"password", "token", "secret", "api_key"})


def _redact_value(value: Any) -> Any:
    """Recursively redact sensitive keys in mapping/sequence structures."""
    if isinstance(value, Mapping):
        return {
            str(k): (
                REDACTED_VALUE
                if str(k).lower() in _SENSITIVE_KEYS
                else _redact_value(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(item) for item in value]
    return value


class AuditLogger:
    """Persistent SQLite WAL audit log for tool execution decisions and outcomes."""

    def __init__(self, db_path: Path | str) -> None:
        """Open or create the audit database and ensure ``audit_log`` exists."""
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else Path(":memory:")
        self._lock = threading.RLock()
        self._closed = False

        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

        with self._lock:
            self._init_schema()

    def _init_schema(self) -> None:
        if str(self.db_path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                tier INTEGER NOT NULL,
                group_name TEXT NOT NULL,
                args_json TEXT NOT NULL,
                decision TEXT NOT NULL,
                tainted INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                error TEXT
            )
            """
        )
        self._conn.commit()

    def record(
        self,
        *,
        tool_name: str,
        tier: int,
        group_name: str,
        args: Mapping[str, Any] | None,
        decision: str,
        tainted: bool,
        outcome: str,
        error: str | None = None,
    ) -> int:
        """Redact sensitive arguments, insert an audit row, and return its row id."""
        sanitized_args = _redact_value(args) if args is not None else {}
        args_json = json.dumps(sanitized_args, sort_keys=True, default=str)
        ts = datetime.now(timezone.utc).isoformat()

        with self._lock:
            if self._closed:
                raise RuntimeError("AuditLogger is closed")
            cursor = self._conn.execute(
                """
                INSERT INTO audit_log (
                    ts, tool_name, tier, group_name, args_json,
                    decision, tainted, outcome, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    tool_name,
                    int(tier),
                    group_name,
                    args_json,
                    decision,
                    int(bool(tainted)),
                    outcome,
                    error,
                ),
            )
            self._conn.commit()
            if cursor.lastrowid is None:
                raise RuntimeError("Failed to retrieve inserted audit_log row id")
            return int(cursor.lastrowid)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent audit rows, newest first."""
        if limit <= 0:
            return []
        with self._lock:
            if self._closed:
                raise RuntimeError("AuditLogger is closed")
            rows = self._conn.execute(
                """
                SELECT id, ts, tool_name, tier, group_name, args_json,
                       decision, tainted, outcome, error
                FROM audit_log
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(row) for row in rows]

    def close(self) -> None:
        """Checkpoint WAL if applicable and close the SQLite connection."""
        with self._lock:
            if self._closed:
                return
            try:
                if str(self.db_path) != ":memory:":
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.Error:
                pass
            finally:
                self._conn.close()
                self._closed = True
