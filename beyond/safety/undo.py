"""Reversible file operations: OS trash, timestamped backups, and atomic writes."""

from __future__ import annotations

from datetime import UTC, datetime
import os
from pathlib import Path
import shutil
import tempfile

import send2trash

__all__ = ["atomic_write_text", "backup_file", "trash_file"]


def trash_file(path: Path) -> Path:
    """Move an existing file to the OS trash/recycle bin and return its resolved path.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        IsADirectoryError: If ``path`` is a directory rather than a file.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {target}")
    if not target.is_file():
        raise IsADirectoryError(f"Expected a file, got directory: {target}")

    resolved = target.resolve()
    send2trash.send2trash(str(target))
    return resolved


def backup_file(path: Path, backup_dir: Path) -> Path | None:
    """Copy ``path`` to a timestamped ``.bak`` file in ``backup_dir``.

    Returns the backup ``Path`` if ``path`` exists and is a file, or ``None``
    if ``path`` does not exist (or is not a regular file).
    """
    src = Path(path)
    if not src.exists() or not src.is_file():
        return None

    dest_dir = Path(backup_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    backup_path = dest_dir / f"{src.stem}.{stamp}{src.suffix}.bak"
    shutil.copy2(src, backup_path)
    return backup_path


def atomic_write_text(
    path: Path,
    content: str,
    backup_dir: Path | None = None,
    encoding: str = "utf-8",
) -> Path:
    """Atomically write ``content`` to ``path`` using a temp file and ``os.replace``.

    Creates parent directories if needed. If ``backup_dir`` is provided and
    ``path`` already exists, creates a timestamped backup first.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if backup_dir is not None and target.exists():
        backup_file(target, backup_dir)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())

        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return target.resolve()
