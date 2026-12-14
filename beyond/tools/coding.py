"""Sandboxed coding agent tools for tree inspection, search, reading, patching, and testing."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import re
import subprocess
import sys

from beyond.safety.sandbox import SandboxViolation, validate_path
from beyond.safety.undo import atomic_write_text
from beyond.tools.meta import tool

_SKIP_DIRS: frozenset[str] = frozenset({".git", ".venv", "__pycache__"})
_ALLOWED_RUNNERS: frozenset[str] = frozenset({"pytest", "unittest"})
_MAX_PATCH_LINES = 200
_MAX_READ_LINES = 400
_MAX_SEARCH_FILE_BYTES = 1_000_000
_MAX_TREE_ENTRIES = 500


def _resolve_path(
    raw_path: str,
    resolved_dirs: tuple[Path, ...],
    *,
    must_exist: bool = True,
) -> tuple[Path | None, str | None]:
    """Validate ``raw_path`` against ``resolved_dirs`` using ``validate_path``."""
    raw = (raw_path or "").strip()
    if not raw or "\x00" in raw:
        return None, "Access denied: invalid or empty path."
    if not resolved_dirs:
        return None, "Access denied: no project directories are configured."

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = resolved_dirs[0] / candidate

    try:
        resolved = validate_path(candidate, resolved_dirs, must_exist=must_exist)
    except SandboxViolation as exc:
        return None, f"Access denied: {exc}"
    except FileNotFoundError as exc:
        return None, f"Not found: {exc}"
    except OSError as exc:
        return None, f"Invalid path '{raw_path}': {exc}"

    return resolved, None


def _iter_tree_lines(
    directory: Path,
    prefix: str,
    depth: int,
    max_depth: int,
    lines: list[str],
) -> None:
    """Recursively collect formatted tree lines up to ``max_depth``."""
    if depth >= max_depth or len(lines) >= _MAX_TREE_ENTRIES:
        return

    try:
        entries = sorted(
            directory.iterdir(),
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
    except OSError:
        return

    for entry in entries:
        if entry.name in _SKIP_DIRS or entry.is_symlink():
            continue
        if len(lines) >= _MAX_TREE_ENTRIES:
            lines.append(f"{prefix}... (truncated)")
            return
        if entry.is_dir():
            lines.append(f"{prefix}{entry.name}/")
            _iter_tree_lines(entry, prefix + "  ", depth + 1, max_depth, lines)
        else:
            lines.append(f"{prefix}{entry.name}")


def _search_file(
    file_path: Path,
    base_dir: Path,
    regex: re.Pattern[str],
    matches: list[str],
    limit: int,
) -> None:
    """Search a single text file for ``regex`` matches and append to ``matches``."""
    try:
        if file_path.stat().st_size > _MAX_SEARCH_FILE_BYTES:
            return
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return

    try:
        rel = file_path.relative_to(base_dir)
    except ValueError:
        rel = file_path

    for line_no, line in enumerate(text.splitlines(), start=1):
        if regex.search(line):
            snippet = line.rstrip()[:200]
            matches.append(f"{rel.as_posix()}:{line_no}: {snippet}")
            if len(matches) >= limit:
                return


def make_coding_tools(
    project_dirs: Sequence[Path],
    backup_dir: Path | None = None,
) -> list[Callable]:
    """Create sandboxed coding agent tools restricted to ``project_dirs``.

    Args:
        project_dirs: Allowed project root directories. Relative paths resolve
            against ``project_dirs[0]``.
        backup_dir: Optional directory for timestamped backups before ``code_patch``.

    Returns:
        List of ``[code_tree, code_search, code_read, code_patch, run_tests]``.
    """
    resolved_dirs: tuple[Path, ...] = tuple(
        Path(d).expanduser().resolve() for d in project_dirs
    )

    @tool(tier=0, group="coding", timeout=10.0)
    def code_tree(root: str = ".", max_depth: int = 3) -> str:
        """List directory tree entries inside the project sandbox."""
        resolved, err = _resolve_path(root, resolved_dirs, must_exist=True)
        if err is not None or resolved is None:
            return err or "Access denied."
        if not resolved.is_dir():
            return f"Not a directory: {resolved}"

        bounded_depth = max(0, min(int(max_depth), 10))
        lines = [f"{resolved.name}/"]
        _iter_tree_lines(resolved, "  ", 0, bounded_depth, lines)
        return "\n".join(lines)

    @tool(tier=0, group="coding", timeout=10.0)
    def code_search(pattern: str, root: str = ".", max_results: int = 30) -> str:
        """Search files in the project sandbox using regex or substring matching."""
        if not pattern:
            return "Search pattern must not be empty."

        resolved, err = _resolve_path(root, resolved_dirs, must_exist=True)
        if err is not None or resolved is None:
            return err or "Access denied."

        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        limit = max(1, min(int(max_results), 200))
        matches: list[str] = []

        if resolved.is_file():
            _search_file(resolved, resolved.parent, regex, matches, limit)
        elif resolved.is_dir():
            stack = [resolved]
            while stack and len(matches) < limit:
                current = stack.pop()
                try:
                    children = sorted(
                        current.iterdir(),
                        key=lambda p: p.name.lower(),
                    )
                except OSError:
                    continue
                subdirs: list[Path] = []
                for child in children:
                    if child.name in _SKIP_DIRS or child.is_symlink():
                        continue
                    if child.is_dir():
                        subdirs.append(child)
                    elif child.is_file():
                        _search_file(child, resolved, regex, matches, limit)
                        if len(matches) >= limit:
                            break
                stack.extend(reversed(subdirs))
        else:
            return f"Not a file or directory: {resolved}"

        if not matches:
            return f"No matches for {pattern!r} in {resolved}."
        return "\n".join(matches)

    @tool(tier=0, group="coding", timeout=10.0)
    def code_read(path: str, start_line: int = 1, end_line: int = 120) -> str:
        """Read a bounded range of numbered lines from a file in the project sandbox."""
        resolved, err = _resolve_path(path, resolved_dirs, must_exist=True)
        if err is not None or resolved is None:
            return err or "Access denied."
        if not resolved.is_file():
            return f"Not a file: {resolved}"

        start = max(1, int(start_line))
        end = max(start, min(int(end_line), start + _MAX_READ_LINES - 1))

        try:
            all_lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            return f"Could not read '{resolved}': {exc}"

        total = len(all_lines)
        selected = all_lines[start - 1 : end]
        actual_end = start + len(selected) - 1 if selected else start - 1
        header = f"[{resolved.name} lines {start}-{actual_end} of {total}]"
        numbered = [f"{idx}: {line}" for idx, line in enumerate(selected, start=start)]
        return "\n".join([header, *numbered])

    @tool(tier=1, group="coding", timeout=15.0)
    def code_patch(path: str, target: str, replacement: str) -> str:
        """Atomically replace a unique target snippet (max 200 lines) with optional backup."""
        if not target:
            return "Patch rejected: target must not be empty."

        target_count = len(target.splitlines())
        repl_count = len(replacement.splitlines())
        if target_count > _MAX_PATCH_LINES or repl_count > _MAX_PATCH_LINES:
            return (
                f"Patch rejected: target ({target_count} lines) and replacement "
                f"({repl_count} lines) must not exceed {_MAX_PATCH_LINES} lines."
            )

        resolved, err = _resolve_path(path, resolved_dirs, must_exist=True)
        if err is not None or resolved is None:
            return err or "Access denied."
        if not resolved.is_file():
            return f"Not a file: {resolved}"

        try:
            content = resolved.read_text(encoding="utf-8")
        except OSError as exc:
            return f"Could not read '{resolved}': {exc}"

        occurrences = content.count(target)
        if occurrences == 0:
            return f"Patch failed: target text not found in {resolved}."
        if occurrences > 1:
            return (
                f"Patch failed: target text matched {occurrences} times in {resolved}; "
                "provide more context for a unique match."
            )

        updated = content.replace(target, replacement, 1)
        try:
            atomic_write_text(resolved, updated, backup_dir=backup_dir)
        except OSError as exc:
            return f"Patch failed while writing '{resolved}': {exc}"

        return f"Patched {resolved} ({target_count} -> {repl_count} lines)."

    @tool(tier=1, group="coding", timeout=30.0)
    def run_tests(project_dir: str = ".", runner: str = "pytest") -> str:
        """Run an allowlisted Python test runner ('pytest' or 'unittest') in the sandbox."""
        if runner not in _ALLOWED_RUNNERS:
            return (
                f"Rejected: runner {runner!r} is not allowed. "
                f"Use one of: {', '.join(sorted(_ALLOWED_RUNNERS))}."
            )

        validated_dir, err = _resolve_path(project_dir, resolved_dirs, must_exist=True)
        if err is not None or validated_dir is None:
            return err or "Access denied."
        if not validated_dir.is_dir():
            return f"Not a directory: {validated_dir}"

        try:
            proc = subprocess.run(
                [sys.executable, "-m", runner],
                cwd=validated_dir,
                capture_output=True,
                text=True,
                timeout=25,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            return f"Test run ({runner}) timed out after 25s in {validated_dir}."
        except OSError as exc:
            return f"Failed to run {runner}: {exc}"

        output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        output = output.strip()
        if len(output) > 4000:
            output = "... (truncated)\n" + output[-4000:]
        return f"Exit code {proc.returncode}\n{output}".strip()

    return [code_tree, code_search, code_read, code_patch, run_tests]
