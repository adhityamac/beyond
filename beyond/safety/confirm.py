"""Code-side confirmation gate for Tier 2 Beyond actions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CONFIRM_PREFIX = "CONFIRM_REQUIRED:"

_YES_CONFIRMATIONS = frozenset(
    {"yes", "confirm", "confirmed", "yes confirm", "yes do it", "proceed", "confirm action"}
)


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


def strip_llm_confirm(arguments: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strip any LLM-supplied ``confirm`` flag so only code can approve actions."""
    if not arguments:
        return {}
    return {k: v for k, v in arguments.items() if k != "confirm"}
