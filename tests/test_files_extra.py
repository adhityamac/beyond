"""Tests for beyond.tools.files_extra sandboxed file and note tools."""

from __future__ import annotations

from pathlib import Path

from beyond.safety import CONFIRM_PREFIX
from beyond.tools.files_extra import make_file_extra_tools


def _make_tools(tmp_path: Path, notes_dir: Path | None = None):
    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    primary.mkdir()
    secondary.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    tools = make_file_extra_tools([primary, secondary], notes_dir=notes_dir)
    return primary, secondary, outside, tools


def test_create_folder_relative_and_secondary(tmp_path: Path) -> None:
    primary, secondary, _, (create_folder, _, _, _) = _make_tools(tmp_path)

    res1 = create_folder("projects/alpha")
    assert "Created folder" in res1
    assert (primary / "projects" / "alpha").is_dir()

    res2 = create_folder("projects/alpha")
    assert "already exists" in res2.lower()

    sec_target = secondary / "archive"
    res3 = create_folder(str(sec_target))
    assert "Created folder" in res3
    assert sec_target.is_dir()


def test_create_folder_rejects_traversal_and_invalid(tmp_path: Path) -> None:
    primary, _, outside, (create_folder, _, _, _) = _make_tools(tmp_path)

    assert "Access denied" in create_folder("../outside/evil")
    assert not (outside / "evil").exists()

    assert "Access denied" in create_folder("sub/../../outside/evil2")
    assert not (outside / "evil2").exists()

    assert "Access denied" in create_folder(str(outside / "abs_evil"))
    assert not (outside / "abs_evil").exists()

    assert "Invalid path" in create_folder("")
    assert "Invalid path" in create_folder("bad\x00path")

    existing_file = primary / "file.txt"
    existing_file.write_text("hi", encoding="utf-8")
    assert "already exists as a file" in create_folder("file.txt")


def test_move_file_basic_and_into_directory(tmp_path: Path) -> None:
    primary, secondary, _, (_, move_file, _, _) = _make_tools(tmp_path)
    src = primary / "draft.txt"
    src.write_text("hello", encoding="utf-8")

    res = move_file("draft.txt", "renamed.txt")
    assert "Moved" in res
    assert not src.exists()
    assert (primary / "renamed.txt").read_text(encoding="utf-8") == "hello"

    dest_dir = secondary / "inbox"
    dest_dir.mkdir()
    res2 = move_file("renamed.txt", str(dest_dir))
    assert "Moved" in res2
    assert not (primary / "renamed.txt").exists()
    assert (dest_dir / "renamed.txt").read_text(encoding="utf-8") == "hello"


def test_move_file_overwrite_and_confirmation_gate(tmp_path: Path) -> None:
    primary, _, _, (_, move_file, _, _) = _make_tools(tmp_path)
    src = primary / "new.txt"
    dst = primary / "existing.txt"
    src.write_text("new content", encoding="utf-8")
    dst.write_text("old content", encoding="utf-8")

    # Destination exists and overwrite=False -> refused
    res_refuse = move_file("new.txt", "existing.txt")
    assert "already exists" in res_refuse.lower()
    assert src.exists()
    assert dst.read_text(encoding="utf-8") == "old content"

    # overwrite=True without confirm=True -> CONFIRM_REQUIRED gate
    res_gate = move_file("new.txt", "existing.txt", overwrite=True, confirm=False)
    assert res_gate.startswith(CONFIRM_PREFIX)
    assert src.exists()
    assert dst.read_text(encoding="utf-8") == "old content"

    # overwrite=True with confirm=True -> succeeds
    res_ok = move_file("new.txt", "existing.txt", overwrite=True, confirm=True)
    assert "Moved" in res_ok
    assert not src.exists()
    assert dst.read_text(encoding="utf-8") == "new content"


def test_move_file_rejects_traversal(tmp_path: Path) -> None:
    primary, _, outside, (_, move_file, _, _) = _make_tools(tmp_path)
    (primary / "a.txt").write_text("a", encoding="utf-8")
    (outside / "b.txt").write_text("b", encoding="utf-8")

    assert "Access denied" in move_file("a.txt", "../outside/stolen.txt")
    assert (primary / "a.txt").exists()
    assert not (outside / "stolen.txt").exists()

    assert "Access denied" in move_file(str(outside / "b.txt"), "b.txt")
    assert (outside / "b.txt").exists()
    assert not (primary / "b.txt").exists()


def test_write_note_sanitization_and_append(tmp_path: Path) -> None:
    primary, _, _, (_, _, write_note, _) = _make_tools(tmp_path)

    res1 = write_note("Meeting Notes: Q1/2026!", "# Agenda")
    expected_path = primary / "BeyondNotes" / "meeting-notes-q1-2026.md"
    assert "Saved note" in res1
    assert expected_path.read_text(encoding="utf-8") == "# Agenda"

    res2 = write_note("Meeting Notes: Q1/2026!", "- Item 1", append=True)
    assert "Appended" in res2
    assert expected_path.read_text(encoding="utf-8") == "# Agenda\n- Item 1"

    # Path traversal in title is sanitized into a safe slug inside notes_dir
    res3 = write_note("../../etc/passwd", "safe")
    assert "Saved note" in res3
    assert (primary / "BeyondNotes" / "etc-passwd.md").read_text(encoding="utf-8") == "safe"

    # Trailing .md is not doubled
    write_note("daily_log.md", "entry")
    assert (primary / "BeyondNotes" / "daily_log.md").read_text(encoding="utf-8") == "entry"

    # Empty or punctuation-only title is rejected
    assert "valid note title" in write_note("   ", "x").lower()
    assert "valid note title" in write_note("...", "x").lower()


def test_write_note_custom_notes_dir_sandboxed(tmp_path: Path) -> None:
    primary = tmp_path / "primary"
    outside = tmp_path / "outside"
    primary.mkdir()
    outside.mkdir()

    # Custom notes_dir inside allowed_dirs works
    _, _, write_note_ok, _ = make_file_extra_tools([primary], notes_dir=primary / "Notes")
    res = write_note_ok("Todo", "buy milk")
    assert "Saved note" in res
    assert (primary / "Notes" / "todo.md").read_text(encoding="utf-8") == "buy milk"

    # Custom notes_dir outside allowed_dirs is rejected
    _, _, write_note_bad, _ = make_file_extra_tools([primary], notes_dir=outside)
    assert "Access denied" in write_note_bad("Todo", "escape")
    assert not (outside / "todo.md").exists()


def test_delete_file_confirmation_and_sandbox(tmp_path: Path) -> None:
    primary, _, outside, (_, _, _, delete_file) = _make_tools(tmp_path)
    target = primary / "secret.txt"
    target.write_text("data", encoding="utf-8")

    # Unconfirmed delete returns CONFIRM_REQUIRED and leaves file intact
    res_gate = delete_file("secret.txt")
    assert res_gate.startswith(CONFIRM_PREFIX)
    assert target.exists()

    # Confirmed delete removes the file
    res_ok = delete_file("secret.txt", confirm=True)
    assert "Deleted" in res_ok
    assert not target.exists()

    # Directory cannot be deleted via delete_file
    folder = primary / "keep_dir"
    folder.mkdir()
    assert "directory" in delete_file("keep_dir", confirm=True).lower()
    assert folder.is_dir()

    # Outside file cannot be deleted even with confirm=True
    outside_file = outside / "protected.txt"
    outside_file.write_text("safe", encoding="utf-8")
    assert "Access denied" in delete_file("../outside/protected.txt", confirm=True)
    assert outside_file.exists()


def test_empty_allowed_dirs_rejected() -> None:
    create_folder, move_file, write_note, delete_file = make_file_extra_tools([])
    assert "Access denied" in create_folder("a")
    assert "Access denied" in move_file("a", "b")
    assert "Access denied" in write_note("a", "b")
    assert "Access denied" in delete_file("a", confirm=True)
