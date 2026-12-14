"""Tiered action safety classification and confirmation gates for Beyond."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

CONFIRM_PREFIX = "CONFIRM_REQUIRED:"

_ALWAYS_CONFIRM_TOOLS = frozenset({"delete_file", "close_window"})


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


_YES_CONFIRMATIONS = frozenset(
    {"yes", "yeah", "yep", "yup", "confirm", "confirmed", "proceed", "do it", "go ahead", "ok", "okay", "sure"}
)


def is_yes_confirmation(text: str) -> bool:
    """Return True if the raw user utterance is an explicit affirmative confirmation."""
    norm = " ".join(text.lower().strip().rstrip(".!,").split())
    return norm in _YES_CONFIRMATIONS


def strip_llm_confirm(arguments: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strip any LLM-supplied ``confirm`` flag so only code can approve actions."""
    if not arguments:
        return {}
    return {k: v for k, v in arguments.items() if k != "confirm"}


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
