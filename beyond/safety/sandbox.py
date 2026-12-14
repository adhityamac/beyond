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


class SandboxViolation(ValueError):
    """Raised when a path violates sandbox containment or Windows safety rules."""


def _is_within(candidate: Path, base: Path) -> bool:
    """Return True if ``candidate`` is inside ``base`` (case-normalized on Windows)."""
    norm_candidate = Path(os.path.normcase(str(candidate)))
    norm_base = Path(os.path.normcase(str(base)))
    return norm_candidate.is_relative_to(norm_base)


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
) -> Path:
    """Validate and resolve ``raw_path`` within ``allowed_dirs``.

    Rejects empty/whitespace paths, null bytes, UNC and Win32 device prefixes,
    Alternate Data Streams, Windows reserved device names, ``..`` traversal,
    trailing dots/spaces, unresolved 8.3 short-name tilde segments, and
    symlink/junction escapes outside ``allowed_dirs``.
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

    if must_exist and not resolved_path.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved_path}")

    return resolved_path
