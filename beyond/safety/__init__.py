"""Tiered action safety classification and confirmation gates for Beyond."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

from beyond.core.policy import resolve_effective_tier, strip_llm_confirm
from beyond.safety.audit import AuditLogger, REDACTED_VALUE, sanitize_args, scrub_secrets
from beyond.safety.injection import InjectionFinding, scan_prompt_injection, wrap_tool_output
from beyond.safety.redact import is_placeholder_address
from beyond.safety.sandbox import DEFAULT_DENIED_GLOBS, SandboxViolation, validate_path
from beyond.safety.undo import atomic_write_text, backup_file, trash_file

__all__ = [
    "ActionTier",
    "AuditLogger",
    "CONFIRM_PREFIX",
    "DEFAULT_DENIED_GLOBS",
    "InjectionFinding",
    "REDACTED_VALUE",
    "SandboxViolation",
    "atomic_write_text",
    "backup_file",
    "classify_tool_tier",
    "is_placeholder_address",
    "is_yes_confirmation",
    "require_confirmation",
    "sanitize_args",
    "scan_prompt_injection",
    "scrub_secrets",
    "strip_llm_confirm",
    "trash_file",
    "validate_path",
    "wrap_tool_output",
]

CONFIRM_PREFIX = "CONFIRM_REQUIRED:"

_YES_CONFIRMATIONS = frozenset(
    {"yes", "confirm", "confirmed", "yes confirm", "yes do it", "proceed", "confirm action"}
)


class ActionTier(str, Enum):
    """Execution safety tier for Beyond tool calls."""

    SAFE_AUTO = "safe_auto"
    CONFIRM_REQUIRED = "confirm_required"


def require_confirmation(action_desc: str, confirmed: bool) -> str | None:
    """Return a confirmation prompt string if ``confirmed`` is False, else None."""
    if not confirmed:
        return (
            f"{CONFIRM_PREFIX} Ask the user to confirm before {action_desc} "
            "(then retry with confirm=True)."
        )
    return None


def is_yes_confirmation(text: str) -> bool:
    """Return True if the raw user utterance is an explicit confirmation phrase."""
    norm = " ".join(text.lower().strip().rstrip(".!,").split())
    return norm in _YES_CONFIRMATIONS


def classify_tool_tier(
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
) -> ActionTier:
    """Classify a tool call as ``SAFE_AUTO`` or ``CONFIRM_REQUIRED``."""
    eff_tier = resolve_effective_tier(tool_name or "", 1, arguments)
    return ActionTier.CONFIRM_REQUIRED if eff_tier >= 2 else ActionTier.SAFE_AUTO
