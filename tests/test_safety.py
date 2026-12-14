"""Tests for beyond.safety tiered action classification and confirmation gates."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from beyond.brain import BeyondBrain
from beyond.config import BeyondConfig
from beyond.memory import MemoryStore
from beyond.safety import (
    CONFIRM_PREFIX,
    ActionTier,
    SandboxViolation,
    classify_tool_tier,
    require_confirmation,
    validate_path,
)
from beyond.tools.apps import make_app_tools
from beyond.tools.files_extra import make_file_extra_tools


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


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.txt",
        r"sub\..\..\outside.txt",
        r"\\server\share\secret.txt",
        "//server/share/secret.txt",
        r"\\?\C:\Windows\System32\cmd.exe",
        r"\\.\PhysicalDrive0",
        "C:relative.txt",
        r"D:sub\file.txt",
        "notes.txt:hidden_stream",
        "file.txt:Zone.Identifier",
    ],
)
def test_sandbox_rejects_adversarial_windows_paths(
    tmp_path: Path, bad_path: str
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    candidate = (
        bad_path
        if bad_path.startswith(("\\", "//")) or (len(bad_path) >= 2 and bad_path[1] == ":")
        else str(allowed / bad_path)
    )
    with pytest.raises(SandboxViolation):
        validate_path(candidate, [allowed])


def test_sandbox_rejects_symlink_or_junction_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    escape_link = allowed / "link_out"
    outside_target = outside / "secret.txt"
    outside_target.write_text("secret", encoding="utf-8")

    # Simulate a Windows junction/symlink whose realpath resolves outside allowed_dirs.
    orig_realpath = os.path.realpath

    def fake_realpath(p: object, **kwargs: object) -> str:
        s = os.fspath(p)
        if "link_out" in str(s):
            return str(outside_target)
        return orig_realpath(p, **kwargs)

    monkeypatch.setattr(os.path, "realpath", fake_realpath)
    with pytest.raises(SandboxViolation, match="outside allowed"):
        validate_path(escape_link, [allowed])


@pytest.mark.parametrize(
    "rel_parts",
    [
        (".ssh", "id_rsa"),
        ("nested", ".ssh", "config"),
        (".env",),
        ("project", ".env"),
        ("server.pem",),
        ("certs", "prod.PEM"),
        ("Chrome", "User Data", "Default", "Login Data"),
        ("Login Data-journal",),
    ],
)
def test_sandbox_rejects_denied_globs(
    tmp_path: Path, rel_parts: tuple[str, ...]
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    target = allowed.joinpath(*rel_parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("sensitive", encoding="utf-8")

    with pytest.raises(SandboxViolation, match="denied pattern"):
        validate_path(target, [allowed])

    # Verify centralized sandbox is also enforced by open_path in beyond/tools/apps.py
    _, _, _, open_path = make_app_tools({}, [allowed])
    res = open_path(str(target))
    assert "Access denied" in res


def test_delete_file_uses_send2trash_and_never_unlinks_on_failure(
    tmp_path: Path,
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    target = allowed / "trash_me.txt"
    target.write_text("bye", encoding="utf-8")

    _, _, _, delete_file = make_file_extra_tools([allowed])

    with patch("beyond.safety.undo.send2trash.send2trash") as m_trash:
        res = delete_file(str(target), confirm=True)
        assert "Deleted" in res
        m_trash.assert_called_once_with(str(target.resolve()))

    # If send2trash fails, delete_file must NOT permanently unlink the file.
    with patch(
        "beyond.safety.undo.send2trash.send2trash",
        side_effect=OSError("recycle bin unavailable"),
    ):
        res_err = delete_file(str(target), confirm=True)
        assert "Could not delete" in res_err
        assert target.exists()


def test_write_note_atomic_and_creates_prewrite_backup(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    backup_dir = tmp_path / "backups"

    _, _, write_note, _ = make_file_extra_tools([allowed], backup_dir=backup_dir)
    write_note("roadmap", "version 1")
    assert not list(backup_dir.glob("*.bak")) if backup_dir.exists() else True

    write_note("roadmap", "version 2")
    backups = list(backup_dir.glob("*.bak"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "version 1"
    assert (allowed / "BeyondNotes" / "roadmap.md").read_text(encoding="utf-8") == "version 2"


def test_audit_table_logs_decisions_and_scrubs_secrets(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    mem = MemoryStore(db_path=db_path, embed_fn=lambda _t: [1.0, 0.0])

    try:
        version = int(mem._conn.execute("PRAGMA user_version;").fetchone()[0])
        assert version == 2

        class StubSpeaker:
            def current_generation(self) -> int:
                return 0

            def is_interrupted(self, _gen: int) -> bool:
                return False

            def say(self, _text: str) -> None:
                pass

        def echo_secret(api_key: str, note: str) -> str:
            return f"ok otp=482910 token=sk-abc1234567890123456789 {note}"

        def deny_tool(path: str) -> str:
            return f"Access denied: {path}"

        def delete_file(path: str, confirm: bool = False) -> str:
            return f"Deleted {path}" if confirm else "CONFIRM_REQUIRED: confirm"

        scripted_responses: list[list[dict]] = [
            # Turn 1 round 1: echo_secret
            [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "echo_secret",
                                    "arguments": {
                                        "api_key": "sk-secretkey1234567890",
                                        "note": "hello",
                                    },
                                }
                            }
                        ],
                    }
                },
            ],
            # Turn 1 round 2: final reply
            [{"message": {"content": "Done."}}],
            # Turn 2 round 1: deny_tool
            [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "deny_tool", "arguments": {"path": "/etc/passwd"}}}
                        ],
                    }
                },
            ],
            # Turn 2 round 2: final reply
            [{"message": {"content": "Denied."}}],
            # Turn 3 round 1: delete_file -> confirm_required
            [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "delete_file", "arguments": {"path": "a.txt"}}}
                        ],
                    }
                },
            ],
            # Turn 3 round 2: final reply
            [{"message": {"content": "Confirm deleting a.txt?"}}],
            # Turn 5 round 1: delete_file -> confirm_required
            [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "delete_file", "arguments": {"path": "b.txt"}}}
                        ],
                    }
                },
            ],
            # Turn 5 round 2: final reply
            [{"message": {"content": "Confirm deleting b.txt?"}}],
        ]
        call_idx = 0

        def fake_chat(**_kw: object):
            nonlocal call_idx
            batch = scripted_responses[call_idx]
            call_idx += 1
            for item in batch:
                yield SimpleNamespace(message=SimpleNamespace(**item["message"]))

        cfg = BeyondConfig(base_dir=tmp_path)
        tools = {
            "echo_secret": echo_secret,
            "deny_tool": deny_tool,
            "delete_file": delete_file,
        }
        brain = BeyondBrain(cfg, mem, StubSpeaker(), tools, chat_fn=fake_chat)
        history: list[dict] = []

        brain.think(history, "echo")
        brain.think(history, "deny")
        brain.think(history, "delete a.txt")
        brain.think(history, "no")

        # Trigger timeout on confirmation
        brain.think(history, "delete b.txt")
        assert brain._pending_confirmation is not None
        name, args, _ = brain._pending_confirmation
        brain._pending_confirmation = (name, args, -1000.0)
        brain.think(history, "yes")

        rows = mem.recent_audit(limit=10)
        decisions = [r["decision"] for r in rows]
        assert "timeout" in decisions
        assert "cancelled" in decisions
        assert "confirm_required" in decisions
        assert "denied" in decisions
        assert "allowed" in decisions

        echo_row = next(r for r in rows if r["tool"] == "echo_secret")
        parsed_args = json.loads(echo_row["args_json"])
        assert parsed_args["api_key"] == "[REDACTED]"
        assert "482910" not in echo_row["result_summary"]
        assert "sk-abc1234567890123456789" not in echo_row["result_summary"]
        assert "[REDACTED]" in echo_row["result_summary"]
    finally:
        mem.close()
