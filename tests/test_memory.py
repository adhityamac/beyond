"""Unit tests for beyond.memory."""

from __future__ import annotations

import json
import sqlite3
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import ollama._utils as ollama_utils
import pytest

from beyond.memory import MemoryStore, make_memory_tools


def _topic_embed(text: str) -> list[float]:
    """Deterministic semantic + token-hashed 16D embedding for isolated unit tests."""
    lower = text.lower()
    vec = np.zeros(16, dtype=np.float32)
    if any(w in lower for w in ("python", "code", "editor", "vscode", "programming")):
        vec[0] += 10.0
    if any(w in lower for w in ("coffee", "espresso", "latte", "drink", "caffeine")):
        vec[1] += 10.0
    if any(w in lower for w in ("cat", "pet", "whiskers", "animal")):
        vec[2] += 10.0
    if any(w in lower for w in ("london", "city", "travel", "uk")):
        vec[3] += 10.0

    # Add deterministic token hashes in dims 4..15 so untagged facts remain distinct.
    for token in lower.split():
        idx = 4 + (zlib.crc32(token.encode("utf-8")) % 12)
        vec[idx] += 1.0
    if float(np.linalg.norm(vec)) == 0.0:
        vec[4] = 1.0
    return vec.tolist()


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    """Create an isolated MemoryStore backed by a temporary SQLite database."""
    s = MemoryStore(
        db_path=tmp_path / "memory.db",
        embed_fn=_topic_embed,
        dedup_threshold=0.90,
    )
    yield s
    s.close()


def test_remember_rejects_empty_or_whitespace_fact(store: MemoryStore) -> None:
    """Empty or whitespace-only facts must raise ValueError."""
    with pytest.raises(ValueError, match="non-empty"):
        store.remember("")
    with pytest.raises(ValueError, match="non-empty"):
        store.remember("   \t\n  ")


def test_remember_saves_and_normalizes_embedding(tmp_path: Path) -> None:
    """Saved rows store unit-normalized float32 embeddings and timestamps."""
    db_path = tmp_path / "mem.db"
    with MemoryStore(db_path=db_path, embed_fn=lambda _: [3.0, 4.0]) as s:
        result = s.remember("  User prefers dark mode  ", category="preference")
        assert result == "Saved."

        items = s.list_all()
        assert len(items) == 1
        assert items[0]["fact"] == "User prefers dark mode"
        assert items[0]["category"] == "preference"

    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT embedding FROM memories").fetchone()
    conn.close()
    vec = np.frombuffer(row[0], dtype=np.float32)
    assert np.allclose(vec, np.array([0.6, 0.8], dtype=np.float32), atol=1e-6)


def test_remember_deduplicates_above_threshold_and_updates_row(store: MemoryStore) -> None:
    """Facts with cosine similarity >= dedup_threshold update the existing row."""
    assert store.remember("User likes drinking coffee", category="general") == "Saved."
    before = store.list_all()[0]

    result = store.remember("User loves drinking espresso coffee", category="drinks")
    assert result == "Updated existing memory."

    after_list = store.list_all()
    assert len(after_list) == 1
    after = after_list[0]
    assert after["id"] == before["id"]
    assert after["fact"] == "User loves drinking espresso coffee"
    assert after["category"] == "drinks"
    assert after["created_at"] == before["created_at"]
    assert after["updated_at"] >= before["updated_at"]


def test_remember_inserts_distinct_facts_below_threshold(store: MemoryStore) -> None:
    """Orthogonal facts below dedup_threshold are stored as separate rows."""
    assert store.remember("User uses VS Code for Python") == "Saved."
    assert store.remember("User has a cat named Whiskers") == "Saved."
    assert len(store.list_all()) == 2


def test_recall_ranks_by_cosine_similarity_and_respects_limit(store: MemoryStore) -> None:
    """Recall returns dictionaries ordered by descending cosine similarity."""
    store.remember("User lives in London", category="personal")
    store.remember("User drinks espresso coffee every morning", category="habit")
    store.remember("User codes in Python", category="work")

    results = store.recall("caffeine latte drink", limit=2)
    assert len(results) == 2
    assert results[0]["fact"] == "User drinks espresso coffee every morning"
    assert results[0]["category"] == "habit"
    assert set(results[0].keys()) == {
        "id",
        "fact",
        "category",
        "score",
        "created_at",
        "updated_at",
    }
    assert results[0]["score"] > results[1]["score"]


def test_recall_empty_query_and_empty_db(store: MemoryStore) -> None:
    """Recall handles empty databases and blank queries without error."""
    assert store.recall("anything") == []

    store.remember("First fact")
    store.remember("Second fact")
    recent = store.recall("   ", limit=5)
    assert [item["fact"] for item in recent] == ["Second fact", "First fact"]
    assert store.recall("First", limit=0) == []


def test_top_relevant_combines_semantic_and_recent_distinct_facts(store: MemoryStore) -> None:
    """top_relevant returns up to k distinct facts mixing semantic hits and recency."""
    # Insert semantic target first (oldest), then newer unrelated facts.
    store.remember("User codes in Python daily")
    store.remember("User has a cat")
    store.remember("User lives in London")
    store.remember("User drinks coffee")

    top = store.top_relevant("programming editor", k=3)
    assert len(top) == 3
    assert len(set(top)) == 3
    assert top[0] == "User codes in Python daily"
    # Most recent fact should also be included in the combined set.
    assert "User drinks coffee" in top

    # Blank query falls back to recent facts.
    assert store.top_relevant("", k=2) == ["User drinks coffee", "User lives in London"]


def test_forget_by_id_substring_semantic_and_missing(store: MemoryStore) -> None:
    """forget deletes by exact ID, substring, or semantic match, and ignores non-matches."""
    store.remember("User uses VS Code")
    store.remember("User drinks espresso")
    store.remember("User lives in London")

    items = store.list_all()
    london_id = next(i["id"] for i in items if "London" in i["fact"])

    # Delete by numeric ID
    assert store.forget(str(london_id)) == "Forgot: User lives in London"
    assert store.forget(str(london_id)) == "No matching memory found."

    # Delete by substring
    assert store.forget("VS Code") == "Forgot: User uses VS Code"

    # Non-matching query must not delete remaining unrelated memory
    assert store.forget("quantum astrophysics") == "No matching memory found."
    assert len(store.list_all()) == 1

    # Delete by semantic similarity (caffeine -> espresso)
    assert store.forget("caffeine") == "Forgot: User drinks espresso"
    assert store.list_all() == []


def test_embed_failure_graceful_fallback_for_remember_recall_forget(tmp_path: Path) -> None:
    """When embed_fn fails, MemoryStore stores empty blobs and uses keyword/recency fallback."""
    def failing_embed(_: str) -> list[float]:
        raise ConnectionError("Ollama daemon unreachable")

    with MemoryStore(db_path=tmp_path / "fallback.db", embed_fn=failing_embed) as s:
        assert s.remember("User prefers tea over coffee", category="drink") == "Saved."
        assert s.remember("User works with Python and SQLite", category="work") == "Saved."

        # Keyword overlap should rank the Python fact first.
        recalled = s.recall("python sqlite", limit=2)
        assert len(recalled) == 2
        assert recalled[0]["fact"] == "User works with Python and SQLite"

        # Empty query / non-matching query still works via recency without crashing.
        assert [r["fact"] for r in s.recall("unrelated", limit=2)] == [
            "User works with Python and SQLite",
            "User prefers tea over coffee",
        ]

        # Forget works via substring/token fallback even without embeddings.
        assert s.forget("tea") == "Forgot: User prefers tea over coffee"
        assert s.forget("nonexistent banana") == "No matching memory found."
        assert len(s.list_all()) == 1


def test_default_embed_calls_ollama_and_normalizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default embed_fn invokes ollama.embed and normalizes to float32."""
    calls: list[tuple[str, str]] = []

    def fake_ollama_embed(*, model: str, input: str, **_kw: object) -> SimpleNamespace:
        calls.append((model, input))
        return SimpleNamespace(embeddings=[[0.0, 3.0, 4.0]])

    monkeypatch.setattr("beyond.memory.ollama.embed", fake_ollama_embed)

    with MemoryStore(db_path=tmp_path / "default_embed.db", embed_model="qwen3-embedding:0.6b") as s:
        assert s.remember("User likes jazz") == "Saved."
        assert calls == [("qwen3-embedding:0.6b", "User likes jazz")]

        results = s.recall("jazz")
        assert len(results) == 1
        assert results[0]["score"] == pytest.approx(1.0, rel=1e-5)


def test_legacy_json_migration_preserves_file_and_runs_only_when_empty(tmp_path: Path) -> None:
    """Legacy memory.json facts migrate once into empty DB while memory.json stays intact."""
    legacy_path = tmp_path / "memory.json"
    original_payload = json.dumps(
        [
            "The user was using Ollama before.",
            "The user prefers concise answers.",
            "   ",
        ],
        indent=2,
    )
    legacy_path.write_text(original_payload, encoding="utf-8")

    db_path = tmp_path / "migrated.db"
    with MemoryStore(db_path=db_path, legacy_json_path=legacy_path, embed_fn=_topic_embed) as s:
        facts = {item["fact"] for item in s.list_all()}
        assert facts == {
            "The user was using Ollama before.",
            "The user prefers concise answers.",
        }

    # memory.json must remain untouched on disk.
    assert legacy_path.read_text(encoding="utf-8") == original_payload

    # Re-opening non-empty DB must not re-import if an item was later forgotten.
    with MemoryStore(db_path=db_path, legacy_json_path=legacy_path, embed_fn=_topic_embed) as s:
        s.forget("concise answers")
        assert len(s.list_all()) == 1

    with MemoryStore(db_path=db_path, legacy_json_path=legacy_path, embed_fn=_topic_embed) as s:
        assert len(s.list_all()) == 1


def test_legacy_json_migration_ignores_corrupt_json(tmp_path: Path) -> None:
    """Malformed legacy JSON logs a warning without crashing initialization."""
    bad_json = tmp_path / "memory.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    with MemoryStore(db_path=tmp_path / "db.db", legacy_json_path=bad_json, embed_fn=_topic_embed) as s:
        assert s.list_all() == []


def test_thread_safety_concurrent_writes_and_reads(store: MemoryStore) -> None:
    """Concurrent remember and recall calls across threads succeed safely."""
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            store.remember(f"Fact number {idx}", category="batch")
            store.recall("Fact")
        except Exception as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(store.list_all()) >= 1


def test_make_memory_tools_and_ollama_schema(store: MemoryStore) -> None:
    """make_memory_tools returns Ollama-compatible tool functions."""
    remember, recall, forget = make_memory_tools(store)

    # Verify Ollama tool schema conversion works cleanly for all 3 tools.
    schemas = [ollama_utils.convert_function_to_tool(fn).model_dump() for fn in (remember, recall, forget)]
    assert [s["function"]["name"] for s in schemas] == ["remember", "recall", "forget"]

    assert recall("anything") == "No memories found."
    assert "Could not save memory" in remember("   ")
    assert remember("User's favourite editor is VS Code", category="preference") == "Saved."

    recalled_text = recall("editor", limit=3)
    assert "(preference) User's favourite editor is VS Code" in recalled_text

    assert forget("VS Code") == "Forgot: User's favourite editor is VS Code"
    assert recall("editor") == "No memories found."


def test_closed_store_raises_runtime_error(tmp_path: Path) -> None:
    """Operations on a closed MemoryStore raise RuntimeError."""
    s = MemoryStore(db_path=tmp_path / "closed.db", embed_fn=_topic_embed)
    s.close()
    s.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        s.list_all()
    with pytest.raises(RuntimeError, match="closed"):
        s.backup(tmp_path / "backups")


def test_wal_mode_and_user_version_migration(tmp_path: Path) -> None:
    """MemoryStore enables WAL mode and sets PRAGMA user_version = 2 transactionally."""
    db_path = tmp_path / "wal_mig.db"
    with MemoryStore(db_path=db_path, embed_fn=_topic_embed) as s:
        journal_mode = s._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        user_version = s._conn.execute("PRAGMA user_version;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert int(user_version) == 2
        s.remember("User likes SQLite WAL mode")

    # Re-opening preserves user_version == 2 and existing data.
    with MemoryStore(db_path=db_path, embed_fn=_topic_embed) as s2:
        assert int(s2._conn.execute("PRAGMA user_version;").fetchone()[0]) == 2
        assert len(s2.list_all()) == 1


def test_backup_creates_valid_sqlite_db_and_prunes_old_backups(tmp_path: Path) -> None:
    """backup() uses sqlite3.Connection.backup() and keeps at most `keep` newest backups."""
    db_path = tmp_path / "mem.db"
    with MemoryStore(db_path=db_path, embed_fn=_topic_embed) as s:
        s.remember("Fact one for backup")
        default_backup = s.backup()
        assert default_backup.parent == db_path.parent / "backups"
        assert default_backup.is_file()

        # Verify the backup is a valid SQLite database containing the remembered fact.
        b_conn = sqlite3.connect(str(default_backup))
        try:
            rows = b_conn.execute("SELECT fact FROM memories").fetchall()
            assert [r[0] for r in rows] == ["Fact one for backup"]
        finally:
            b_conn.close()

        custom_dir = tmp_path / "custom_backups"
        created: list[Path] = []
        for idx in range(4):
            s.remember(f"Backup iteration {idx}")
            created.append(s.backup(backup_dir=custom_dir, keep=2))

        remaining = sorted(custom_dir.glob("*.db"))
        assert len(remaining) == 2
        assert set(remaining) == {created[-2], created[-1]}

        with pytest.raises(ValueError, match="at least 1"):
            s.backup(backup_dir=custom_dir, keep=0)


def test_close_runs_wal_checkpoint_truncate(tmp_path: Path) -> None:
    """close() executes PRAGMA wal_checkpoint(TRUNCATE); before closing the connection."""
    db_path = tmp_path / "checkpoint.db"
    s = MemoryStore(db_path=db_path, embed_fn=_topic_embed)
    s.remember("User tests WAL checkpoint on close")

    executed_sql: list[str] = []
    s._conn.set_trace_callback(executed_sql.append)
    s.close()

    assert any("wal_checkpoint(TRUNCATE)" in stmt for stmt in executed_sql)


def test_memory_embed_read_timeout_degrades_gracefully(tmp_path: Path) -> None:
    """A simulated httpx.ReadTimeout from ports.Embedder degrades to keyword/recency."""
    import httpx
    from beyond.ports import Embedder

    class FailingEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise httpx.ReadTimeout("simulated read timeout")

    embedder = FailingEmbedder()
    assert isinstance(embedder, Embedder)

    with MemoryStore(db_path=tmp_path / "timeout_mem.db", embedder=embedder) as s:
        assert s.remember("User prefers dark mode") == "Saved."
        hits = s.recall("dark mode", limit=3)
        assert len(hits) == 1
        assert "dark mode" in hits[0]["fact"]


def test_memory_store_accepts_ports_embedder_and_tools_import(tmp_path: Path) -> None:
    """MemoryStore accepts a ports.Embedder and beyond.tools.memory_tools exports make_memory_tools."""
    from beyond.ports import Embedder
    from beyond.tools.memory_tools import make_memory_tools as direct_make_tools

    class FakeEmbedder:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(list(texts))
            return [_topic_embed(t) for t in texts]

    embedder = FakeEmbedder()
    assert isinstance(embedder, Embedder)
    assert direct_make_tools is make_memory_tools

    with MemoryStore(db_path=tmp_path / "ports_mem.db", embedder=embedder) as s:
        assert s.remember("User loves Python") == "Saved."
        hits = s.recall("Python", limit=1)
        assert len(hits) == 1
        assert hits[0]["fact"] == "User loves Python"
        assert embedder.calls == [["User loves Python"], ["Python"]]
