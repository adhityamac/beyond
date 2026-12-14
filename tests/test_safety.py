"""Tests for beyond.safety tiered action classification and confirmation gates."""

from __future__ import annotations

import pytest

from beyond.safety import (
    CONFIRM_PREFIX,
    ActionTier,
    classify_tool_tier,
    require_confirmation,
)


def test_action_tier_enum_values() -> None:
    assert ActionTier.SAFE_AUTO == "safe_auto"
    assert ActionTier.CONFIRM_REQUIRED == "confirm_required"
    assert isinstance(ActionTier.SAFE_AUTO, str)
    assert CONFIRM_PREFIX == "CONFIRM_REQUIRED:"


def test_require_confirmation_unconfirmed() -> None:
    msg = require_confirmation("deleting 'notes.txt'", confirmed=False)
    assert msg == (
        "CONFIRM_REQUIRED: Ask the user to confirm before deleting 'notes.txt' "
        "(then retry with confirm=True)."
    )
    assert msg.startswith(CONFIRM_PREFIX)


def test_require_confirmation_confirmed() -> None:
    assert require_confirmation("deleting 'notes.txt'", confirmed=True) is None


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected"),
    [
        ("delete_file", None, ActionTier.CONFIRM_REQUIRED),
        ("delete_file", {"path": "a.txt"}, ActionTier.CONFIRM_REQUIRED),
        ("close_window", {"query": "notepad"}, ActionTier.CONFIRM_REQUIRED),
        ("system_power", {"action": "lock"}, ActionTier.SAFE_AUTO),
        ("system_power", {"action": "LOCK"}, ActionTier.SAFE_AUTO),
        ("system_power", {"action": "sleep"}, ActionTier.CONFIRM_REQUIRED),
        ("system_power", {"action": "restart"}, ActionTier.CONFIRM_REQUIRED),
        ("system_power", {"action": "shutdown"}, ActionTier.CONFIRM_REQUIRED),
        ("system_power", {}, ActionTier.CONFIRM_REQUIRED),
        ("system_power", None, ActionTier.CONFIRM_REQUIRED),
        ("move_file", {"overwrite": True}, ActionTier.CONFIRM_REQUIRED),
        ("move_file", {"overwrite": False}, ActionTier.SAFE_AUTO),
        ("move_file", {}, ActionTier.SAFE_AUTO),
        ("move_file", None, ActionTier.SAFE_AUTO),
        ("create_folder", {"path": "docs"}, ActionTier.SAFE_AUTO),
        ("write_note", {"title": "hi", "content": "x"}, ActionTier.SAFE_AUTO),
        ("volume_control", {"action": "up"}, ActionTier.SAFE_AUTO),
        ("unknown_tool", None, ActionTier.SAFE_AUTO),
    ],
)
def test_classify_tool_tier(
    tool_name: str,
    arguments: dict | None,
    expected: ActionTier,
) -> None:
    assert classify_tool_tier(tool_name, arguments) == expected
