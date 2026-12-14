"""Tiered action safety classification and confirmation gates for Beyond."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

from beyond.safety.audit import AuditLogger, REDACTED_VALUE, sanitize_args, scrub_secrets
from beyond.safety.confirm import (
    CONFIRM_PREFIX,
    is_yes_confirmation,
    require_confirmation,
    strip_llm_confirm,
)
from beyond.safety.sandbox import DEFAULT_DENIED_GLOBS, SandboxViolation, validate_path
from beyond.safety.undo import atomic_write_text, backup_file, trash_file

__all__ = [
    "ActionTier",
    "AuditLogger",
    "CONFIRM_PREFIX",
    "DEFAULT_DENIED_GLOBS",
    "REDACTED_VALUE",
    "SandboxViolation",
    "atomic_write_text",
    "backup_file",
    "classify_tool_tier",
    "is_yes_confirmation",
    "require_confirmation",
    "sanitize_args",
    "scrub_secrets",
    "strip_llm_confirm",
    "trash_file",
    "validate_path",
]

_ALWAYS_CONFIRM_TOOLS = frozenset({"delete_file", "close_window"})


class ActionTier(str, Enum):
    """Execution safety tier for Beyond tool calls."""

    SAFE_AUTO = "safe_auto"
    CONFIRM_REQUIRED = "confirm_required"


def classify_tool_tier(
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
) -> ActionTier:
    """Classify a tool call as ``SAFE_AUTO`` or ``CONFIRM_REQUIRED``."""
    name = (tool_name or "").strip().lower()
    args = arguments or {}

    if name in _ALWAYS_CONFIRM_TOOLS:
        return ActionTier.CONFIRM_REQUIRED

    if name == "system_power":
        action = str(args.get("action", "")).strip().lower()
        if action != "lock":
            return ActionTier.CONFIRM_REQUIRED
        return ActionTier.SAFE_AUTO

    if name == "move_file":
        if bool(args.get("overwrite", False)):
            return ActionTier.CONFIRM_REQUIRED
        return ActionTier.SAFE_AUTO

    return ActionTier.SAFE_AUTO
