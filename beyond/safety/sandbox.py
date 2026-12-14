"""Path sandboxing and Windows-specific traversal/device validation for Beyond."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import re

_RESERVED_DEVICE_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_SHORT_NAME_RE = re.compile(r"~\d+")

DEFAULT_DENIED_GLOBS: tuple[str, ...] = (
    "**/.ssh/**",
    "**/.env",
    "**/*.pem",
    "**/Login Data*",
)


class SandboxViolation(ValueError):
    """Raised when a path violates sandbox containment or Windows safety rules."""


def _is_within(candidate: Path, base: Path) -> bool:
    """Return True if ``candidate`` is inside ``base`` (normcase + realpath + commonpath)."""
    norm_candidate = os.path.normcase(os.path.realpath(candidate))
    norm_base = os.path.normcase(os.path.realpath(base))
    try:
        return os.path.commonpath([norm_candidate, norm_base]) == norm_base
    except ValueError:
        return False


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convert a POSIX-style glob pattern (with ``**``) into a case-insensitive regex."""
    norm = pattern.replace("\\", "/").strip().lower()
    parts: list[str] = ["^"]
    i = 0
    n = len(norm)
    while i < n:
        if norm.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif norm.startswith("/**", i) and i + 3 == n:
            parts.append("(?:/.*)?")
            i += 3
        elif norm.startswith("**", i):
            parts.append(".*")
            i += 2
        elif norm[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif norm[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(norm[i]))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def _matches_denied_glob(path: Path, denied_globs: Sequence[str]) -> str | None:
    """Return the matching denied glob pattern if ``path`` matches any, else None."""
    if not denied_globs:
        return None
    posix = path.as_posix().lower()
    for pat in denied_globs:
        if _glob_to_regex(pat).match(posix):
            return pat
    return None


def _has_unc_or_device_prefix(path_str: str) -> bool:
    """Return True if ``path_str`` uses UNC or Win32 device/extended prefixes."""
    return path_str.replace("\\", "/").startswith("//")


def _validate_raw_string(raw_str: str) -> None:
    """Validate raw path string before filesystem resolution."""
    if not raw_str or not raw_str.strip():
        raise SandboxViolation("Empty or whitespace-only path is not allowed.")

    if "\x00" in raw_str:
        raise SandboxViolation("Null byte in path is not allowed.")

    if _has_unc_or_device_prefix(raw_str):
        raise SandboxViolation(
            f"UNC or Win32 device/extended-length path is not allowed: {raw_str!r}"
        )

    has_drive = (
        len(raw_str) >= 2
        and raw_str[0].isascii()
        and raw_str[0].isalpha()
        and raw_str[1] == ":"
    )
    if has_drive:
        if len(raw_str) == 2 or raw_str[2] not in ("/", "\\"):
            raise SandboxViolation(f"Drive-relative path is not allowed: {raw_str!r}")
        after_drive = raw_str[2:]
    else:
        after_drive = raw_str

    if ":" in after_drive:
        raise SandboxViolation(f"Alternate Data Stream (':') is not allowed: {raw_str!r}")

    segments = [seg for seg in re.split(r"[/\\]+", after_drive) if seg]
    for seg in segments:
        if seg == "..":
            raise SandboxViolation(f"Path traversal ('..') is not allowed: {raw_str!r}")
        if seg != "." and seg != seg.rstrip(" ."):
            raise SandboxViolation(
                f"Trailing dot or space in path segment is not allowed: {seg!r}"
            )
        stem = seg.rstrip(" .").split(".", 1)[0].rstrip(" ")
        if stem.upper() in _RESERVED_DEVICE_NAMES:
            raise SandboxViolation(f"Reserved Windows device name is not allowed: {seg!r}")


def validate_path(
    raw_path: str | Path,
    allowed_dirs: Sequence[Path],
    *,
    must_exist: bool = False,
    denied_globs: Sequence[str] | None = DEFAULT_DENIED_GLOBS,
) -> Path:
    """Validate and resolve ``raw_path`` within ``allowed_dirs``.

    Rejects empty/whitespace paths, null bytes, UNC and Win32 device prefixes,
    Alternate Data Streams, Windows reserved device names, ``..`` traversal,
    trailing dots/spaces, unresolved 8.3 short-name tilde segments,
    symlink/junction escapes outside ``allowed_dirs``, and ``denied_globs``.
    """
    if not isinstance(raw_path, (str, Path)):
        raise SandboxViolation(f"Invalid path type: {type(raw_path).__name__}")

    raw_str = raw_path if isinstance(raw_path, str) else os.fspath(raw_path)
    _validate_raw_string(raw_str)

    if not allowed_dirs:
        raise SandboxViolation("No allowed directories configured.")

    allowed_resolved = [
        (Path(os.path.realpath(d)), Path(d).resolve(strict=False))
        for d in allowed_dirs
    ]

    real_path = Path(os.path.realpath(raw_str))
    resolved_path = Path(raw_str).resolve(strict=False)

    if _has_unc_or_device_prefix(str(real_path)) or _has_unc_or_device_prefix(
        str(resolved_path)
    ):
        raise SandboxViolation(
            f"Resolved path escapes to UNC or device namespace: {raw_str!r}"
        )

    for part in (*real_path.parts, *resolved_path.parts):
        if _SHORT_NAME_RE.search(part):
            raise SandboxViolation(
                f"Unresolved 8.3 short-name segment is not allowed: {part!r}"
            )

    if not any(
        _is_within(real_path, allowed_real) and _is_within(resolved_path, allowed_res)
        for allowed_real, allowed_res in allowed_resolved
    ):
        raise SandboxViolation(f"Path is outside allowed directories: {raw_str!r}")

    if denied_globs:
        matched = _matches_denied_glob(real_path, denied_globs) or _matches_denied_glob(
            resolved_path, denied_globs
        )
        if matched is not None:
            raise SandboxViolation(
                f"Path matches denied pattern {matched!r}: {raw_str!r}"
            )

    if must_exist and not resolved_path.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved_path}")

    return resolved_path
