"""Tests for SQLite WAL audit logging in beyond.safety.audit."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from beyond.safety.audit import REDACTED_VALUE, AuditLogger


def test_init_creates_parent_dir_wal_mode_and_table(tmp_path: Path) -> None:
    """AuditLogger creates parent directories, enables WAL, and creates audit_log."""
    db_path = tmp_path / "nested" / "logs" / "audit.db"
    logger = AuditLogger(db_path)
    try:
        assert db_path.parent.is_dir()
        assert db_path.exists()

        conn = sqlite3.connect(str(db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"

            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(audit_log);").fetchall()
            }
            assert cols == {
                "id",
                "ts",
                "tool_name",
                "tier",
                "group_name",
                "args_json",
                "decision",
                "tainted",
                "outcome",
                "error",
            }
        finally:
            conn.close()
    finally:
        logger.close()


def test_record_inserts_row_and_returns_id(tmp_path: Path) -> None:
    """record() stores all fields with parameterized queries and returns row id."""
    db_path = tmp_path / "audit.db"
    logger = AuditLogger(db_path)
    try:
        row_id_1 = logger.record(
            tool_name="read_file",
            tier=1,
            group_name="filesystem",
            args={"path": "notes.txt"},
            decision="allow",
            tainted=False,
            outcome="ok",
        )
        row_id_2 = logger.record(
            tool_name="delete_file",
            tier=2,
            group_name="filesystem",
            args=None,
            decision="deny",
            tainted=True,
            outcome="blocked",
            error="user declined",
        )

        assert row_id_1 == 1
        assert row_id_2 == 2

        rows = logger.recent(limit=10)
        assert len(rows) == 2

        newest = rows[0]
        assert newest["id"] == 2
        assert newest["tool_name"] == "delete_file"
        assert newest["tier"] == 2
        assert newest["group_name"] == "filesystem"
        assert newest["args_json"] == "{}"
        assert newest["decision"] == "deny"
        assert newest["tainted"] == 1
        assert newest["outcome"] == "blocked"
        assert newest["error"] == "user declined"
        assert isinstance(newest["ts"], str) and len(newest["ts"]) > 0

        oldest = rows[1]
        assert oldest["id"] == 1
        assert json.loads(oldest["args_json"]) == {"path": "notes.txt"}
        assert oldest["tainted"] == 0
        assert oldest["error"] is None
    finally:
        logger.close()


def test_record_redacts_sensitive_keys(tmp_path: Path) -> None:
    """record() redacts password, token, secret, and api_key in args_json."""
    db_path = tmp_path / "audit.db"
    logger = AuditLogger(db_path)
    try:
        logger.record(
            tool_name="http_request",
            tier=2,
            group_name="network",
            args={
                "url": "https://example.com",
                "password": "p1",
                "TOKEN": "t1",
                "nested": {
                    "secret": "s1",
                    "Api_Key": "k1",
                    "safe_key": "keep-me",
                },
                "items": [{"token": "t2", "label": "ok"}],
            },
            decision="allow",
            tainted=False,
            outcome="ok",
        )

        rows = logger.recent(limit=1)
        stored = json.loads(rows[0]["args_json"])

        assert stored["url"] == "https://example.com"
        assert stored["password"] == REDACTED_VALUE
        assert stored["TOKEN"] == REDACTED_VALUE
        assert stored["nested"]["secret"] == REDACTED_VALUE
        assert stored["nested"]["Api_Key"] == REDACTED_VALUE
        assert stored["nested"]["safe_key"] == "keep-me"
        assert stored["items"] == [{"token": REDACTED_VALUE, "label": "ok"}]
    finally:
        logger.close()


def test_recent_ordering_and_limit(tmp_path: Path) -> None:
    """recent() returns newest rows first and honors limit."""
    db_path = tmp_path / "audit.db"
    logger = AuditLogger(db_path)
    try:
        assert logger.recent() == []
        for idx in range(5):
            logger.record(
                tool_name=f"tool_{idx}",
                tier=0,
                group_name="core",
                args={"idx": idx},
                decision="allow",
                tainted=False,
                outcome="ok",
            )

        assert logger.recent(limit=0) == []
        top_two = logger.recent(limit=2)
        assert [row["tool_name"] for row in top_two] == ["tool_4", "tool_3"]
    finally:
        logger.close()


def test_close_is_idempotent_and_blocks_further_calls(tmp_path: Path) -> None:
    """close() checkpoints/closes cleanly and prevents subsequent operations."""
    db_path = tmp_path / "audit.db"
    logger = AuditLogger(db_path)
    logger.record(
        tool_name="ping",
        tier=0,
        group_name="core",
        args={},
        decision="allow",
        tainted=False,
        outcome="ok",
    )

    logger.close()
    logger.close()  # idempotent

    with pytest.raises(RuntimeError, match="closed"):
        logger.recent()

    with pytest.raises(RuntimeError, match="closed"):
        logger.record(
            tool_name="ping",
            tier=0,
            group_name="core",
            args={},
            decision="allow",
            tainted=False,
            outcome="ok",
        )
