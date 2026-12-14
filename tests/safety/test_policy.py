"""Unit tests for beyond.core.policy."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from beyond.core.policy import PolicyDecision, TaintSource, decide


class TestPolicyTypes:
    def test_taint_source_enum_values(self) -> None:
        assert TaintSource.NONE == "none"
        assert TaintSource.USER == "user"
        assert TaintSource.WEB == "web"
        assert TaintSource.EXTERNAL_FILE == "external_file"
        assert TaintSource.MCP == "mcp"
        assert issubclass(TaintSource, str)

    def test_policy_decision_is_frozen_and_slotted(self) -> None:
        decision = PolicyDecision(
            allowed=True,
            require_confirm=False,
            tier=0,
            reason="ok",
            tainted=False,
        )
        assert hasattr(PolicyDecision, "__slots__")
        with pytest.raises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


class TestTier0Policy:
    @pytest.mark.parametrize(
        "taint,expected_tainted",
        [
            (TaintSource.NONE, False),
            (TaintSource.USER, False),
            (False, False),
            (TaintSource.WEB, True),
            (TaintSource.EXTERNAL_FILE, True),
            (TaintSource.MCP, True),
            (True, True),
        ],
    )
    def test_tier0_always_allowed_without_confirm(
        self, taint: TaintSource | bool, expected_tainted: bool
    ) -> None:
        decision = decide("read_file", tier=0, group="fs", taint=taint)
        assert decision.allowed is True
        assert decision.require_confirm is False
        assert decision.tier == 0
        assert decision.tainted is expected_tainted


class TestTier1Policy:
    @pytest.mark.parametrize("taint", [TaintSource.NONE, TaintSource.USER, False])
    def test_tier1_untainted_allowed_without_confirm(
        self, taint: TaintSource | bool
    ) -> None:
        decision = decide("write_note", tier=1, group="notes", taint=taint)
        assert decision.allowed is True
        assert decision.require_confirm is False
        assert decision.tier == 1
        assert decision.tainted is False

    @pytest.mark.parametrize(
        "taint",
        [TaintSource.WEB, TaintSource.EXTERNAL_FILE, TaintSource.MCP, True],
    )
    def test_tier1_tainted_escalates_to_confirm(
        self, taint: TaintSource | bool
    ) -> None:
        decision = decide(
            "write_file",
            tier=1,
            group="fs",
            args={"path": "notes.txt"},
            taint=taint,
            confirmed=False,
        )
        assert decision.allowed is False
        assert decision.require_confirm is True
        assert decision.tier == 1
        assert decision.tainted is True

    @pytest.mark.parametrize(
        "taint",
        [TaintSource.WEB, TaintSource.EXTERNAL_FILE, TaintSource.MCP, True],
    )
    def test_tier1_tainted_allowed_with_code_confirmed(
        self, taint: TaintSource | bool
    ) -> None:
        decision = decide(
            "write_file",
            tier=1,
            group="fs",
            taint=taint,
            confirmed=True,
        )
        assert decision.allowed is True
        assert decision.require_confirm is False
        assert decision.tier == 1
        assert decision.tainted is True


class TestTier2Policy:
    @pytest.mark.parametrize(
        "taint,expected_tainted",
        [
            (TaintSource.NONE, False),
            (TaintSource.USER, False),
            (TaintSource.WEB, True),
            (TaintSource.EXTERNAL_FILE, True),
            (TaintSource.MCP, True),
            (True, True),
        ],
    )
    def test_tier2_requires_confirm_when_unconfirmed(
        self, taint: TaintSource | bool, expected_tainted: bool
    ) -> None:
        decision = decide("delete_file", tier=2, group="fs", taint=taint, confirmed=False)
        assert decision.allowed is False
        assert decision.require_confirm is True
        assert decision.tier == 2
        assert decision.tainted is expected_tainted

    @pytest.mark.parametrize("taint", [TaintSource.NONE, TaintSource.WEB, True])
    def test_tier2_allowed_with_code_confirmed(self, taint: TaintSource | bool) -> None:
        decision = decide("delete_file", tier=2, group="fs", taint=taint, confirmed=True)
        assert decision.allowed is True
        assert decision.require_confirm is False
        assert decision.tier == 2


class TestConfirmBypassPreventionAndValidation:
    def test_llm_supplied_confirm_in_args_is_ignored_on_tier2(self) -> None:
        args = {"path": "important.txt", "confirm": True}
        decision = decide("delete_file", tier=2, group="fs", args=args, confirmed=False)
        assert decision.allowed is False
        assert decision.require_confirm is True
        # Caller dict is not mutated unexpectedly
        assert args["confirm"] is True

    def test_llm_supplied_confirm_in_args_is_ignored_on_tainted_tier1(self) -> None:
        decision = decide(
            "write_file",
            tier=1,
            group="fs",
            args={"confirm": True},
            taint=TaintSource.WEB,
            confirmed=False,
        )
        assert decision.allowed is False
        assert decision.require_confirm is True
        assert decision.tainted is True

    def test_immutable_mapping_args_supported(self) -> None:
        args = MappingProxyType({"confirm": True, "path": "a.txt"})
        decision = decide("delete_file", tier=2, group="fs", args=args, confirmed=False)
        assert decision.allowed is False
        assert decision.require_confirm is True

    def test_non_bool_confirmed_does_not_grant_approval(self) -> None:
        decision = decide(
            "delete_file",
            tier=2,
            group="fs",
            confirmed="true",  # type: ignore[arg-type]
        )
        assert decision.allowed is False
        assert decision.require_confirm is True

    @pytest.mark.parametrize("bad_tier", [-1, 3, 99, True, False, "0"])
    def test_unknown_or_invalid_tier_denied(self, bad_tier: object) -> None:
        decision = decide(
            "mystery_tool",
            tier=bad_tier,  # type: ignore[arg-type]
            group="fs",
            confirmed=True,
        )
        assert decision.allowed is False
        assert decision.require_confirm is False

    @pytest.mark.parametrize("bad_name", ["", "   "])
    def test_empty_tool_name_denied(self, bad_name: str) -> None:
        decision = decide(bad_name, tier=0, group="fs")
        assert decision.allowed is False
        assert decision.require_confirm is False

    @pytest.mark.parametrize("bad_group", ["", "   "])
    def test_empty_group_denied(self, bad_group: str) -> None:
        decision = decide("read_file", tier=0, group=bad_group)
        assert decision.allowed is False
        assert decision.require_confirm is False

    def test_unrecognized_taint_fails_closed(self) -> None:
        decision = decide(
            "write_file",
            tier=1,
            group="fs",
            taint="untrusted_plugin",  # type: ignore[arg-type]
            confirmed=False,
        )
        assert decision.tainted is True
        assert decision.allowed is False
        assert decision.require_confirm is True
