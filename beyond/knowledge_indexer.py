"""Document chunking and folder scanning helpers for KnowledgeBase."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from beyond.safety.redact import redact_text

logger = logging.getLogger(__name__)

_SKIP_DIR_NAMES = frozenset({"venv", "__pycache__", "node_modules"})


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


def discover_index_candidates(
    folders: Sequence[Path],
    extensions: tuple[str, ...],
    max_file_bytes: int,
) -> tuple[list[Path], list[tuple[str, float]], set[str]]:
    """Walk ``folders`` and collect eligible ``(resolved_path, mtime)`` pairs."""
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

    return resolved_folders, candidate_files, seen_paths


def index_folder_candidates(
    conn: sqlite3.Connection,
    lock: threading.RLock,
    ensure_open: Callable[[], None],
    embed_blob_fn: Callable[[str], bytes],
    folders: Sequence[Path],
    *,
    force: bool = False,
    extensions: tuple[str, ...] = (".md", ".txt", ".py", ".json", ".toml"),
    max_file_bytes: int = 512_000,
) -> dict[str, int]:
    """Scan ``folders``, prune deleted files, and embed/upsert changed chunks."""
    resolved_folders, candidate_files, seen_paths = discover_index_candidates(
        folders, extensions, max_file_bytes
    )

    with lock:
        ensure_open()
        existing_rows = conn.execute(
            "SELECT file_path, MAX(mtime) AS mtime FROM doc_chunks GROUP BY file_path"
        ).fetchall()
        existing_mtimes: dict[str, float] = {
            str(row["file_path"]): float(row["mtime"]) for row in existing_rows
        }

        for db_path_str in list(existing_mtimes.keys()):
            if db_path_str in seen_paths:
                continue
            db_file = Path(db_path_str)
            if any(db_file.is_relative_to(folder) for folder in resolved_folders):
                conn.execute("DELETE FROM doc_chunks WHERE file_path = ?", (db_path_str,))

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
        embedded_chunks = [(idx, chunk, embed_blob_fn(chunk)) for idx, chunk in enumerate(chunks)]

        with lock:
            ensure_open()
            conn.execute("DELETE FROM doc_chunks WHERE file_path = ?", (file_str,))
            for idx, chunk, blob in embedded_chunks:
                conn.execute(
                    """
                    INSERT INTO doc_chunks (file_path, chunk_idx, mtime, content, embedding)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (file_str, idx, mtime, chunk, blob),
                )
            conn.commit()
        indexed_files += 1

    with lock:
        ensure_open()
        conn.commit()
        total_chunks = int(conn.execute("SELECT COUNT(*) FROM doc_chunks").fetchone()[0])

    return {
        "indexed_files": indexed_files,
        "skipped_files": skipped_files,
        "total_chunks": total_chunks,
    }
