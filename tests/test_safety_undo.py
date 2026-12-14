"""Unit tests for beyond.safety.undo."""

from __future__ import annotations

import os
from pathlib import Path
import re
from unittest.mock import patch

import pytest

from beyond.safety.undo import atomic_write_text, backup_file, trash_file


class TestTrashFile:
    """Tests for trash_file."""

    def test_trashes_existing_file_and_returns_resolved_path(self, tmp_path: Path) -> None:
        target = tmp_path / "sample.txt"
        target.write_text("hello", encoding="utf-8")

        with patch("beyond.safety.undo.send2trash.send2trash") as mock_trash:
            result = trash_file(target)

        mock_trash.assert_called_once_with(str(target))
        assert result == target.resolve()

    def test_raises_for_missing_file(self, tmp_path: Path) -> None:
        missing = tmp_path / "missing.txt"
        with patch("beyond.safety.undo.send2trash.send2trash") as mock_trash:
            with pytest.raises(FileNotFoundError):
                trash_file(missing)
        mock_trash.assert_not_called()

    def test_raises_for_directory(self, tmp_path: Path) -> None:
        subdir = tmp_path / "folder"
        subdir.mkdir()
        with patch("beyond.safety.undo.send2trash.send2trash") as mock_trash:
            with pytest.raises(IsADirectoryError):
                trash_file(subdir)
        mock_trash.assert_not_called()


class TestBackupFile:
    """Tests for backup_file."""

    def test_returns_none_when_file_missing(self, tmp_path: Path) -> None:
        backup_dir = tmp_path / "backups"
        result = backup_file(tmp_path / "nope.txt", backup_dir)
        assert result is None
        assert not backup_dir.exists()

    def test_returns_none_for_directory(self, tmp_path: Path) -> None:
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        backup_dir = tmp_path / "backups"
        result = backup_file(subdir, backup_dir)
        assert result is None

    def test_creates_backup_dir_and_copies_with_timestamp(self, tmp_path: Path) -> None:
        src = tmp_path / "notes.md"
        src.write_text("important content", encoding="utf-8")
        backup_dir = tmp_path / "nested" / "backups"

        bak = backup_file(src, backup_dir)

        assert bak is not None
        assert backup_dir.is_dir()
        assert bak.parent == backup_dir
        assert bak.exists()
        assert bak.read_text(encoding="utf-8") == "important content"
        assert re.fullmatch(r"notes\.\d{8}T\d{12}\.md\.bak", bak.name)

    def test_backup_without_suffix(self, tmp_path: Path) -> None:
        src = tmp_path / "README"
        src.write_text("readme", encoding="utf-8")
        backup_dir = tmp_path / "backups"

        bak = backup_file(src, backup_dir)

        assert bak is not None
        assert re.fullmatch(r"README\.\d{8}T\d{12}\.bak", bak.name)


class TestAtomicWriteText:
    """Tests for atomic_write_text."""

    def test_creates_parent_dirs_and_writes_new_file(self, tmp_path: Path) -> None:
        target = tmp_path / "a" / "b" / "config.txt"
        result = atomic_write_text(target, "line1\nline2\n")

        assert result == target.resolve()
        assert target.read_text(encoding="utf-8") == "line1\nline2\n"
        # No leftover temp files in parent directory
        assert [p.name for p in target.parent.iterdir()] == ["config.txt"]

    def test_overwrites_existing_and_creates_backup(self, tmp_path: Path) -> None:
        target = tmp_path / "data.txt"
        target.write_text("old", encoding="utf-8")
        backup_dir = tmp_path / "backups"

        atomic_write_text(target, "new", backup_dir=backup_dir)

        assert target.read_text(encoding="utf-8") == "new"
        backups = list(backup_dir.iterdir())
        assert len(backups) == 1
        assert backups[0].read_text(encoding="utf-8") == "old"

    def test_does_not_create_backup_if_target_did_not_exist(self, tmp_path: Path) -> None:
        target = tmp_path / "fresh.txt"
        backup_dir = tmp_path / "backups"

        atomic_write_text(target, "content", backup_dir=backup_dir)

        assert target.read_text(encoding="utf-8") == "content"
        assert not backup_dir.exists()

    def test_cleans_up_temp_file_on_replace_failure(self, tmp_path: Path) -> None:
        target = tmp_path / "fail.txt"
        target.write_text("original", encoding="utf-8")

        with patch("beyond.safety.undo.os.replace", side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                atomic_write_text(target, "broken")

        assert target.read_text(encoding="utf-8") == "original"
        assert [p.name for p in tmp_path.iterdir()] == ["fail.txt"]

    def test_calls_fsync_before_replace(self, tmp_path: Path) -> None:
        target = tmp_path / "synced.txt"
        with patch("beyond.safety.undo.os.fsync", wraps=os.fsync) as mock_fsync:
            atomic_write_text(target, "durable")

        mock_fsync.assert_called_once()
        assert target.read_text(encoding="utf-8") == "durable"
