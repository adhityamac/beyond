"""Data export, zip-slip-safe restore, and privacy wipe utilities."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import shutil
from typing import Any
import zipfile

from beyond.safety.undo import trash_file

__all__ = [
    "ZipSlipError",
    "export_data",
    "privacy_wipe",
    "restore_data",
]


class ZipSlipError(ValueError):
    """Raised when an archive member attempts path traversal outside target_dir."""


def _resolve_safe_member(member_name: str, target_root: Path) -> Path:
    """Validate an archive member name and resolve it strictly inside ``target_root``."""
    if not member_name:
        raise ZipSlipError("Empty archive member name")
    if member_name.startswith(("/", "\\")):
        raise ZipSlipError(f"Absolute path in archive member: {member_name}")
    if ":" in member_name:
        raise ZipSlipError(f"Drive letter or colon in archive member: {member_name}")

    parts = [p for p in member_name.replace("\\", "/").split("/") if p and p != "."]
    if not parts or ".." in parts:
        raise ZipSlipError(f"Path traversal in archive member: {member_name}")

    dest = (target_root / Path(*parts)).resolve()
    if dest == target_root or not dest.is_relative_to(target_root):
        raise ZipSlipError(f"Archive member escapes target directory: {member_name}")
    return dest


def export_data(files: Sequence[Path], out_zip: Path) -> Path:
    """Archive existing files into ``out_zip`` using relative arcnames (``path.name``)."""
    out_path = Path(out_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for raw_path in files:
            src = Path(raw_path)
            if src.is_file():
                zf.write(src, arcname=src.name)

    return out_path


def restore_data(zip_path: Path, target_dir: Path) -> list[Path]:
    """Validate all archive members against zip-slip and extract into ``target_dir``."""
    archive_path = Path(zip_path)
    target_root = Path(target_dir).resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as zf:
        plan = [
            (info, _resolve_safe_member(info.filename, target_root))
            for info in zf.infolist()
        ]

        restored: list[Path] = []
        for info, dest in plan:
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue

            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            restored.append(dest)

    return restored


def privacy_wipe(files: Sequence[Path], *, confirm: bool = False) -> dict[str, Any]:
    """Preview or remove existing files via OS trash (falling back to ``unlink``)."""
    existing = [Path(f) for f in files if Path(f).is_file()]
    targets = [str(p) for p in existing]

    if not confirm:
        return {
            "dry_run": True,
            "targets": targets,
            "deleted": [],
        }

    deleted: list[str] = []
    for path in existing:
        try:
            trash_file(path)
        except Exception:
            path.unlink(missing_ok=True)
        deleted.append(str(path))

    return {
        "dry_run": False,
        "targets": targets,
        "deleted": deleted,
    }
