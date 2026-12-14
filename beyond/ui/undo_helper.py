"""Undo backup discovery and atomic rollback helpers for the HUD."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from beyond.safety.undo import atomic_write_text

_BACKUP_NAME_RE = re.compile(
    r"^(?P<stem>.+)\.(?P<stamp>\d{8}T\d{12,14})(?P<suffix>\.[^.]+)?\.bak$"
)

__all__ = ["UndoItem", "discover_undo_items", "perform_rollback"]


@dataclass(frozen=True, slots=True)
class UndoItem:
    """Descriptor for a 1-click file rollback target."""

    item_id: str
    label: str
    backup_path: Path
    target_path: Path
    created_at: str = ""
    rollback_fn: Callable[[], Any] | None = None


def _extract_target_from_audit(audit_entries: Sequence[Mapping[str, Any]]) -> dict[str, Path]:
    """Map file basenames to candidate target paths from recent audit rows."""
    by_name: dict[str, Path] = {}
    for row in audit_entries:
        raw_args = row.get("args_json")
        if not isinstance(raw_args, str) or not raw_args.strip():
            continue
        try:
            parsed = json.loads(raw_args)
        except Exception:
            continue
        if not isinstance(parsed, Mapping):
            continue
        for key in ("path", "file_path", "target", "target_path"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                candidate = Path(val.strip())
                by_name.setdefault(candidate.name, candidate)
    return by_name


def discover_undo_items(
    backup_dir: Path | None,
    audit_entries: Sequence[Mapping[str, Any]] = (),
    search_root: Path | None = None,
    limit: int = 10,
) -> list[UndoItem]:
    """Discover recent ``.bak`` backups in ``backup_dir`` and resolve rollback targets."""
    if backup_dir is None or not Path(backup_dir).is_dir():
        return []
    audit_targets = _extract_target_from_audit(audit_entries)
    items: list[UndoItem] = []
    backups = sorted(Path(backup_dir).glob("*.bak"), key=lambda p: p.name, reverse=True)
    for bak in backups:
        match = _BACKUP_NAME_RE.fullmatch(bak.name)
        if not match:
            continue
        orig_name = f"{match.group('stem')}{match.group('suffix') or ''}"
        target = audit_targets.get(orig_name)
        if target is None and search_root is not None and Path(search_root).is_dir():
            target = Path(search_root) / orig_name
        if target is None:
            continue
        stamp = match.group("stamp")
        items.append(
            UndoItem(
                item_id=bak.name,
                label=f"{orig_name} ({stamp})",
                backup_path=bak,
                target_path=target,
                created_at=stamp,
            )
        )
        if len(items) >= limit:
            break
    return items


def perform_rollback(item: UndoItem, *, backup_dir: Path | None = None) -> Path:
    """Restore ``item.target_path`` atomically from ``item.backup_path``."""
    if item.rollback_fn is not None:
        item.rollback_fn()
        return item.target_path
    content = item.backup_path.read_text(encoding="utf-8")
    return atomic_write_text(item.target_path, content, backup_dir=backup_dir)
