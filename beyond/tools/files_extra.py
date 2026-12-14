"""Sandboxed file organization and note-taking tools for Beyond."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

from beyond.safety import require_confirmation
from beyond.safety.sandbox import SandboxViolation, validate_path
from beyond.safety.undo import atomic_write_text, trash_file
from beyond.tools.meta import tool

_SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9_-]+")
_SLUG_DASH_RE = re.compile(r"-{2,}")


def _is_within_allowed_dirs(target: Path, allowed_dirs: Sequence[Path]) -> bool:
    """Return True if resolved ``target`` sits inside any directory in ``allowed_dirs``."""
    return any(target.is_relative_to(root) for root in allowed_dirs)


def _resolve_sandboxed_path(
    raw_path: str,
    resolved_dirs: tuple[Path, ...],
) -> tuple[Path | None, str | None]:
    """Resolve ``raw_path`` inside ``resolved_dirs`` (relative paths use ``resolved_dirs[0]``)."""
    raw = (raw_path or "").strip()
    if not raw or "\x00" in raw:
        return None, "Invalid path."
    if not resolved_dirs:
        return None, "Access denied: no allowed directories are configured."

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = resolved_dirs[0] / candidate

    try:
        resolved = validate_path(candidate, resolved_dirs)
    except SandboxViolation as exc:
        return None, f"Access denied: {exc}"
    except OSError as exc:
        return None, f"Invalid path '{raw_path}': {exc}"

    return resolved, None


def _sanitize_note_slug(title: str) -> str:
    """Convert a note title into a filesystem-safe lowercase slug."""
    cleaned = (title or "").strip()
    if cleaned.lower().endswith(".md"):
        cleaned = cleaned[:-3].strip()
    slug = _SLUG_UNSAFE_RE.sub("-", cleaned.lower())
    slug = _SLUG_DASH_RE.sub("-", slug).strip("-_")
    return slug


def make_file_extra_tools(
    allowed_dirs: Sequence[Path],
    notes_dir: Path | None = None,
) -> tuple[
    Callable[[str], str],
    Callable[[str, str, bool, bool], str],
    Callable[[str, str, bool], str],
    Callable[[str, bool], str],
]:
    """Create sandboxed file organization and note tools.

    Args:
        allowed_dirs: Directories that all file operations are restricted to.
            Relative paths resolve against ``allowed_dirs[0]``.
        notes_dir: Optional directory for ``write_note``. Defaults to
            ``allowed_dirs[0] / "BeyondNotes"``. Must sit inside ``allowed_dirs``.

    Returns:
        Tuple of ``(create_folder, move_file, write_note, delete_file)``.
    """
    resolved_dirs: tuple[Path, ...] = tuple(
        Path(d).expanduser().resolve() for d in allowed_dirs
    )

    @tool(tier=1, group="files", timeout=10.0)
    def create_folder(path: str) -> str:
        """Create a folder inside the allowed directories.

        Args:
            path: Folder path (absolute or relative to the primary allowed directory).
        """
        resolved, err = _resolve_sandboxed_path(path, resolved_dirs)
        if err is not None or resolved is None:
            return err or "Invalid path."

        if resolved.exists():
            if resolved.is_dir():
                return f"Folder already exists: {resolved}."
            return f"Cannot create folder: '{resolved}' already exists as a file."

        try:
            resolved.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return f"Could not create folder '{resolved}': {exc}"

        return f"Created folder {resolved}."

    @tool(tier=1, group="files", timeout=10.0)
    def move_file(
        source: str,
        destination: str,
        overwrite: bool = False,
        confirm: bool = False,
    ) -> str:
        """Move or rename a file or folder inside the allowed directories.

        Args:
            source: Existing source file or folder path.
            destination: Target file or folder path.
            overwrite: Whether to replace an existing destination.
            confirm: Must be True to proceed when ``overwrite=True``.
        """
        src, src_err = _resolve_sandboxed_path(source, resolved_dirs)
        if src_err is not None or src is None:
            return src_err or "Invalid source path."

        dst, dst_err = _resolve_sandboxed_path(destination, resolved_dirs)
        if dst_err is not None or dst is None:
            return dst_err or "Invalid destination path."

        if not src.exists():
            return f"Source not found: {src}."

        target_dst = dst
        if dst.exists() and dst.is_dir() and src.is_file():
            target_dst = (dst / src.name).resolve()
            if not _is_within_allowed_dirs(target_dst, resolved_dirs):
                return f"Access denied: '{destination}' is outside allowed directories."

        if src == target_dst:
            return f"Source and destination are the same: {src}."

        if target_dst.exists() and not overwrite:
            return (
                f"Destination already exists: {target_dst}. "
                "Set overwrite=True to replace it."
            )

        if overwrite:
            gate = require_confirmation(
                f"overwriting '{target_dst}' with '{src}'",
                confirmed=confirm,
            )
            if gate is not None:
                return gate

        try:
            target_dst.parent.mkdir(parents=True, exist_ok=True)
            if target_dst.exists() and overwrite:
                if target_dst.is_dir():
                    shutil.rmtree(target_dst)
                else:
                    target_dst.unlink()
            shutil.move(str(src), str(target_dst))
        except OSError as exc:
            return f"Could not move '{src}' to '{target_dst}': {exc}"

        return f"Moved {src} to {target_dst}."

    @tool(tier=1, group="files", timeout=10.0)
    def write_note(title: str, content: str, append: bool = False) -> str:
        """Write or append a Markdown note inside the sandboxed notes directory.

        Args:
            title: Note title (sanitized to ``<slug>.md``).
            content: Markdown body text to write or append.
            append: If True, append to an existing note instead of overwriting.
        """
        if not resolved_dirs:
            return "Access denied: no allowed directories are configured."

        if notes_dir is not None:
            nd = Path(notes_dir).expanduser()
            if not nd.is_absolute():
                nd = resolved_dirs[0] / nd
            try:
                base_notes_dir = validate_path(nd, resolved_dirs)
            except (SandboxViolation, OSError) as exc:
                return f"Access denied: {exc}"
        else:
            base_notes_dir = (resolved_dirs[0] / "BeyondNotes").resolve()
            if not _is_within_allowed_dirs(base_notes_dir, resolved_dirs):
                return "Access denied: notes directory is outside allowed directories."

        slug = _sanitize_note_slug(title)
        if not slug:
            return "Please provide a valid note title."

        try:
            note_path = validate_path(base_notes_dir / f"{slug}.md", resolved_dirs)
        except (SandboxViolation, OSError) as exc:
            return f"Access denied: {exc}"

        if not note_path.is_relative_to(base_notes_dir):
            return "Access denied: note path escapes allowed directories."

        try:
            if append and note_path.exists():
                existing = note_path.read_text(encoding="utf-8")
                separator = "" if (not existing or existing.endswith("\n") or not content) else "\n"
                atomic_write_text(note_path, existing + separator + content, encoding="utf-8")
                return f"Appended to note {note_path}."
            atomic_write_text(note_path, content, encoding="utf-8")
        except OSError as exc:
            return f"Could not write note '{note_path}': {exc}"

        return f"Saved note {note_path}."

    @tool(tier=2, group="files", timeout=10.0)
    def delete_file(path: str, confirm: bool = False) -> str:
        """Delete a file inside the allowed directories after confirmation.

        Args:
            path: File path to delete.
            confirm: Must be True to actually delete the file.
        """
        target, err = _resolve_sandboxed_path(path, resolved_dirs)
        if err is not None or target is None:
            return err or "Invalid path."

        if not target.exists() and not target.is_symlink():
            return f"File not found: {target}."

        if target.is_dir():
            return f"Cannot delete '{target}': path is a directory, not a file."

        gate = require_confirmation(f"deleting '{target}'", confirmed=confirm)
        if gate is not None:
            return gate

        try:
            if target.is_symlink() and not target.exists():
                target.unlink()
            else:
                try:
                    trash_file(target)
                except (OSError, RuntimeError):
                    target.unlink()
        except OSError as exc:
            return f"Could not delete '{target}': {exc}"

        return f"Deleted {target}."

    return create_folder, move_file, write_note, delete_file
