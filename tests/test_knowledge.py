"""Unit tests for beyond.knowledge and beyond.tools.knowledge_tools."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from beyond.knowledge import KnowledgeBase, chunk_text
from beyond.tools.knowledge_tools import make_knowledge_tools


def _topic_embed(text: str) -> list[float]:
    """Deterministic semantic + token-hashed 16D embedding for isolated tests."""
    lower = text.lower()
    vec = np.zeros(16, dtype=np.float32)
    if any(w in lower for w in ("python", "pytest", "asyncio", "code")):
        vec[0] += 10.0
    if any(w in lower for w in ("recipe", "pasta", "garlic", "cooking")):
        vec[1] += 10.0
    if any(w in lower for w in ("docker", "kubernetes", "deploy", "container")):
        vec[2] += 10.0
    if any(w in lower for w in ("budget", "finance", "invoice", "tax")):
        vec[3] += 10.0

    for token in lower.split():
        idx = 4 + (zlib.crc32(token.encode("utf-8")) % 12)
        vec[idx] += 1.0
    if float(np.linalg.norm(vec)) == 0.0:
        vec[4] = 1.0
    return vec.tolist()


@pytest.fixture
def kb(tmp_path: Path) -> KnowledgeBase:
    """Create an isolated KnowledgeBase backed by a temporary SQLite DB."""
    instance = KnowledgeBase(db_path=tmp_path / "knowledge.db", embed_fn=_topic_embed)
    yield instance
    instance.close()


def test_chunk_text_empty_and_short() -> None:
    """Empty or whitespace-only input returns []; short text returns one chunk."""
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []
    assert chunk_text("  hello world  ", chunk_size=50, overlap=10) == ["hello world"]


def test_chunk_text_overlapping_windows() -> None:
    """Long text splits into overlapping windows of at most chunk_size characters."""
    text = "".join(chr(ord("a") + (i % 26)) for i in range(25))
    chunks = chunk_text(text, chunk_size=10, overlap=3)
    # step = 7 -> [0:10], [7:17], [14:24], [21:25]
    assert len(chunks) == 4
    assert all(len(c) <= 10 for c in chunks)
    assert chunks[0] == text[0:10]
    assert chunks[1] == text[7:17]
    assert chunks[0][-3:] == chunks[1][:3]
    assert chunks[2] == text[14:24]
    assert chunks[3] == text[21:25]


def test_chunk_text_validates_parameters() -> None:
    """Invalid chunk_size or overlap raises ValueError."""
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text("abc", chunk_size=0, overlap=0)
    with pytest.raises(ValueError, match="non-negative"):
        chunk_text("abc", chunk_size=10, overlap=-1)
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunk_text("abc", chunk_size=10, overlap=10)


def test_index_folders_skips_ignored_dirs_and_large_or_unknown_files(
    tmp_path: Path, kb: KnowledgeBase
) -> None:
    """Indexing skips hidden/venv/__pycache__/.git dirs, hidden files, bad exts, and oversized files."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "guide.md").write_text("Python asyncio guide for Beyond.", encoding="utf-8")
    (notes / "config.toml").write_text("[app]\nname = 'beyond'\n", encoding="utf-8")
    (notes / ".secret.md").write_text("hidden file", encoding="utf-8")
    (notes / "image.png").write_bytes(b"\x89PNG\r\n")
    (notes / "huge.txt").write_text("x" * 2000, encoding="utf-8")

    for skip_dir in (".git", ".venv", ".hidden", "venv", "__pycache__"):
        d = notes / skip_dir
        d.mkdir()
        (d / "ignored.py").write_text("print('should not be indexed')", encoding="utf-8")

    stats = kb.index_folders([notes], max_file_bytes=1024)
    assert stats["indexed_files"] == 2
    assert stats["skipped_files"] == 0
    assert stats["total_chunks"] == 2


def test_index_folders_incremental_mtime_skip_and_force_reindex(
    tmp_path: Path, kb: KnowledgeBase
) -> None:
    """Unchanged files are skipped by mtime unless modified or force=True."""
    notes = tmp_path / "docs"
    notes.mkdir()
    doc = notes / "notes.md"
    doc.write_text("Initial python notes.", encoding="utf-8")

    first = kb.index_folders([notes])
    assert first == {"indexed_files": 1, "skipped_files": 0, "total_chunks": 1}

    second = kb.index_folders([notes])
    assert second == {"indexed_files": 0, "skipped_files": 1, "total_chunks": 1}

    forced = kb.index_folders([notes], force=True)
    assert forced == {"indexed_files": 1, "skipped_files": 0, "total_chunks": 1}

    # Update content and bump mtime explicitly to avoid filesystem timestamp granularity issues.
    doc.write_text("Updated docker deployment notes.", encoding="utf-8")
    stat = doc.stat()
    os.utime(doc, (stat.st_atime, stat.st_mtime + 5.0))

    modified = kb.index_folders([notes])
    assert modified == {"indexed_files": 1, "skipped_files": 0, "total_chunks": 1}

    results = kb.search("docker deployment", limit=5)
    assert len(results) == 1
    assert "Updated docker deployment notes." in results[0]["content"]


def test_index_folders_removes_deleted_files_and_preserves_other_folders(
    tmp_path: Path, kb: KnowledgeBase
) -> None:
    """Deleting a file removes its chunks without touching other indexed folders."""
    folder_a = tmp_path / "a"
    folder_b = tmp_path / "b"
    folder_a.mkdir()
    folder_b.mkdir()

    file_a = folder_a / "a.txt"
    file_b = folder_b / "b.txt"
    file_a.write_text("Alpha pasta recipe", encoding="utf-8")
    file_b.write_text("Beta python script", encoding="utf-8")

    kb.index_folders([folder_a, folder_b])
    assert kb.search("pasta", limit=5)

    file_a.unlink()
    stats = kb.index_folders([folder_a])
    assert stats["total_chunks"] == 1
    assert kb.search("pasta", limit=5) == [] or all(
        "Alpha" not in r["content"] for r in kb.search("pasta", limit=5)
    )
    assert len(kb.search("python", limit=5)) == 1


def test_embeddings_stored_as_unit_normalized_float32(tmp_path: Path) -> None:
    """Stored doc_chunks and sessions embeddings are unit-normalized float32 blobs."""
    db_path = tmp_path / "norm.db"
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.txt").write_text("hello world", encoding="utf-8")

    with KnowledgeBase(db_path=db_path, embed_fn=lambda _: [3.0, 4.0]) as k:
        k.index_folders([notes])
        k.save_session_summary("Discussed architecture", turns_count=4)

    conn = sqlite3.connect(str(db_path))
    doc_blob = conn.execute("SELECT embedding FROM doc_chunks").fetchone()[0]
    sess_blob = conn.execute("SELECT embedding FROM sessions").fetchone()[0]
    conn.close()

    expected = np.array([0.6, 0.8], dtype=np.float32)
    assert np.allclose(np.frombuffer(doc_blob, dtype=np.float32), expected, atol=1e-6)
    assert np.allclose(np.frombuffer(sess_blob, dtype=np.float32), expected, atol=1e-6)


def test_search_cosine_ranking_and_limit(tmp_path: Path, kb: KnowledgeBase) -> None:
    """Search ranks semantically closest chunks first and honors limit."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "cooking.md").write_text("Garlic pasta recipe with olive oil.", encoding="utf-8")
    (notes / "python.md").write_text("Pytest fixtures for python asyncio code.", encoding="utf-8")
    (notes / "finance.md").write_text("Quarterly budget and invoice tracking.", encoding="utf-8")

    kb.index_folders([notes])

    hits = kb.search("python pytest", limit=2)
    assert len(hits) == 2
    assert "Pytest fixtures" in hits[0]["content"]
    assert hits[0]["score"] > hits[1]["score"]
    assert kb.search("", limit=5) == []
    assert kb.search("python", limit=0) == []


def test_embed_failure_graceful_fallback(tmp_path: Path) -> None:
    """When embed_fn raises, indexing/saving stores empty blobs and search falls back to keywords."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.txt").write_text("Kubernetes container deployment checklist", encoding="utf-8")
    (notes / "b.txt").write_text("Homemade sourdough bread recipe", encoding="utf-8")

    def _failing_embed(_: str) -> list[float]:
        raise RuntimeError("Ollama offline")

    with KnowledgeBase(db_path=tmp_path / "fallback.db", embed_fn=_failing_embed) as k:
        stats = k.index_folders([notes])
        assert stats["indexed_files"] == 2
        assert stats["total_chunks"] == 2

        hits = k.search("kubernetes container", limit=2)
        assert len(hits) == 2
        assert "Kubernetes" in hits[0]["content"]
        assert hits[0]["score"] > hits[1]["score"]

        sid = k.save_session_summary("Reviewed kubernetes deployment", turns_count=6)
        assert sid >= 1
        sessions = k.recall_sessions("kubernetes", limit=2)
        assert len(sessions) == 1
        assert "kubernetes" in sessions[0]["summary"].lower()


def test_session_summary_save_and_recall(kb: KnowledgeBase) -> None:
    """save_session_summary validates input and recall_sessions ranks relevant sessions first."""
    with pytest.raises(ValueError, match="non-empty"):
        kb.save_session_summary("   ")

    kb.save_session_summary("Cooked garlic pasta for dinner", turns_count=3)
    kb.save_session_summary("Debugged python asyncio event loop", turns_count=12)
    kb.save_session_summary("Planned docker container deployment", turns_count=5)

    hits = kb.recall_sessions("python asyncio", limit=2)
    assert len(hits) == 2
    assert "asyncio" in hits[0]["summary"].lower()
    assert hits[0]["turns_count"] == 12

    recent = kb.recall_sessions("", limit=2)
    assert len(recent) == 2
    assert kb.recall_sessions("python", limit=0) == []


def test_closed_knowledge_base_raises(tmp_path: Path) -> None:
    """Operations after close() raise RuntimeError."""
    k = KnowledgeBase(db_path=tmp_path / "closed.db", embed_fn=_topic_embed)
    k.close()
    k.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        k.search("anything")


def test_thread_safety_concurrent_writes_and_reads(kb: KnowledgeBase) -> None:
    """Concurrent session saves and searches complete without SQLite locking errors."""
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            kb.save_session_summary(f"Session {idx} about python code", turns_count=idx)
            kb.recall_sessions("python", limit=3)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors


def test_make_knowledge_tools_end_to_end(tmp_path: Path, kb: KnowledgeBase) -> None:
    """make_knowledge_tools returns working search_notes, index_knowledge, recall_conversations."""
    notes = tmp_path / "vault"
    notes.mkdir()
    (notes / "todo.md").write_text("Finish Beyond Phase 7 knowledge base.", encoding="utf-8")

    search_notes, index_knowledge, recall_conversations = make_knowledge_tools(kb, [notes])

    assert search_notes("Phase 7", 5) == "No matching notes or documents found."
    assert recall_conversations("Phase 7") == "No past conversation summaries found."

    idx_msg = index_knowledge(False)
    assert "Indexed 1 file(s)" in idx_msg
    assert "Total chunks: 1" in idx_msg

    idx_skip = index_knowledge(False)
    assert "skipped 1 unchanged file(s)" in idx_skip

    idx_force = index_knowledge(True)
    assert "Indexed 1 file(s)" in idx_force

    found = search_notes("Phase 7", 3)
    assert "todo.md#0" in found
    assert "Finish Beyond Phase 7 knowledge base." in found

    kb.save_session_summary("Implemented Phase 7 knowledge tools", turns_count=7)
    recalled = recall_conversations("Phase 7")
    assert "7 turns" in recalled
    assert "Implemented Phase 7 knowledge tools" in recalled


def test_background_index_indexes_immediately_and_stops_fast(
    tmp_path: Path, kb: KnowledgeBase
) -> None:
    """start_background_index indexes immediately on a daemon thread and stops without waiting."""
    notes = tmp_path / "bg_notes"
    notes.mkdir()
    (notes / "hello.md").write_text("Background indexing python guide.", encoding="utf-8")

    kb.start_background_index([notes], interval_s=300.0)
    thread = kb._bg_thread
    assert thread is not None
    assert thread.daemon is True
    assert thread.name == "beyond-kb-indexer"

    deadline = time.monotonic() + 2.0
    hits: list[dict] = []
    while time.monotonic() < deadline:
        hits = kb.search("Background indexing", limit=1)
        if hits:
            break
        time.sleep(0.02)

    assert len(hits) == 1
    assert "Background indexing python guide." in hits[0]["content"]

    stop_start = time.monotonic()
    kb.stop_background_index(timeout=1.0)
    stop_elapsed = time.monotonic() - stop_start

    assert stop_elapsed < 0.5
    assert not thread.is_alive()
    assert kb._bg_thread is None
    kb.stop_background_index(timeout=1.0)  # idempotent


def test_background_index_periodic_refresh_and_close_stops_cleanly(
    tmp_path: Path,
) -> None:
    """Periodic background indexing picks up new files and close() stops it cleanly."""
    notes = tmp_path / "periodic_notes"
    notes.mkdir()
    (notes / "a.md").write_text("Initial python notes.", encoding="utf-8")

    k = KnowledgeBase(db_path=tmp_path / "bg_close.db", embed_fn=_topic_embed)
    k.start_background_index([notes], interval_s=0.05)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not k.search("Initial python", limit=1):
        time.sleep(0.02)
    assert k.search("Initial python", limit=1)

    (notes / "b.md").write_text("Periodic docker deployment note.", encoding="utf-8")
    deadline = time.monotonic() + 2.0
    hits: list[dict] = []
    while time.monotonic() < deadline:
        hits = k.search("Periodic docker", limit=1)
        if hits:
            break
        time.sleep(0.02)
    assert len(hits) == 1

    close_start = time.monotonic()
    k.close()
    close_elapsed = time.monotonic() - close_start

    assert close_elapsed < 1.0
    assert k._bg_thread is None
    assert k._closed is True


def test_background_index_validates_interval_and_closed_state(
    tmp_path: Path,
) -> None:
    """start_background_index rejects non-positive intervals and closed instances."""
    k = KnowledgeBase(db_path=tmp_path / "bg_validate.db", embed_fn=_topic_embed)
    with pytest.raises(ValueError, match="positive"):
        k.start_background_index([tmp_path], interval_s=0.0)
    k.close()
    with pytest.raises(RuntimeError, match="closed"):
        k.start_background_index([tmp_path])


def test_embed_read_timeout_degrades_gracefully(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A simulated httpx.ReadTimeout from ports.Embedder degrades to keyword search without raising."""
    import httpx
    from beyond.ports import Embedder

    class FailingEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise httpx.ReadTimeout("simulated read timeout")

    embedder = FailingEmbedder()
    assert isinstance(embedder, Embedder)

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "guide.md").write_text("Python asyncio event loop guide.", encoding="utf-8")

    with KnowledgeBase(db_path=tmp_path / "timeout_kb.db", embedder=embedder) as k:
        with caplog.at_level("WARNING"):
            stats = k.index_folders([notes])
            assert stats["indexed_files"] == 1
            hits = k.search("asyncio", limit=3)
            assert len(hits) == 1
            assert "asyncio" in hits[0]["content"]

            sid = k.save_session_summary("Discussed python asyncio timeout", turns_count=2)
            assert sid > 0
            sessions = k.recall_sessions("asyncio", limit=2)
            assert len(sessions) == 1
            assert "asyncio timeout" in sessions[0]["summary"]

    assert any("timed out" in rec.message.lower() or "failed" in rec.message.lower() for rec in caplog.records)


def test_save_session_summary_embed_false_skips_ollama(tmp_path: Path) -> None:
    """save_session_summary(..., embed=False) writes directly to SQLite without calling Embedder."""
    from beyond.ports import Embedder

    class GuardEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise AssertionError("Embedder must not be called when embed=False")

    embedder = GuardEmbedder()
    assert isinstance(embedder, Embedder)

    with KnowledgeBase(db_path=tmp_path / "no_embed.db", embedder=embedder) as k:
        sid = k.save_session_summary("Clean Ctrl+C shutdown summary", turns_count=3, embed=False)
        assert sid > 0
        rows = k.recall_sessions("", limit=5)
        assert len(rows) == 1
        assert rows[0]["summary"] == "Clean Ctrl+C shutdown summary"


def test_knowledge_base_accepts_ports_embedder(tmp_path: Path) -> None:
    """KnowledgeBase uses an injected ports.Embedder for indexing and search."""
    from beyond.ports import Embedder

    class FakeEmbedder:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(list(texts))
            return [_topic_embed(t) for t in texts]

    embedder = FakeEmbedder()
    assert isinstance(embedder, Embedder)

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "docker.md").write_text("Docker container deployment notes.", encoding="utf-8")

    with KnowledgeBase(db_path=tmp_path / "ports_kb.db", embedder=embedder) as k:
        stats = k.index_folders([notes])
        assert stats["indexed_files"] == 1
        hits = k.search("docker", limit=1)
        assert len(hits) == 1
        assert "Docker" in hits[0]["content"]
        assert len(embedder.calls) == 2
