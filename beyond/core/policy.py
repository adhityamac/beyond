"""Pure policy decision logic and taint tracking for Beyond tool execution."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any


class TaintSource(str, Enum):
    """Origin of data that may influence a tool call."""

    NONE = "none"
    USER = "user"
    WEB = "web"
    EXTERNAL_FILE = "external_file"
    MCP = "mcp"


_TRUSTED_TAINT_SOURCES = frozenset({TaintSource.NONE, TaintSource.USER})
_UNTRUSTED_TAINT_SOURCES = frozenset(
    {TaintSource.WEB, TaintSource.EXTERNAL_FILE, TaintSource.MCP}
)
_VALID_TIERS = frozenset({0, 1, 2})
_ALWAYS_CONFIRM_TOOLS = frozenset({"delete_file", "close_window"})
ALLOWED_PLUGIN_PERMISSIONS = frozenset(
    {
        "web",
        "files_read",
        "files_write",
        "memory",
        "apps",
        "comms",
        "calendar",
        "email",
    }
)


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Immutable authorization outcome for a single tool invocation."""

    allowed: bool
    require_confirm: bool
    tier: int
    reason: str
    tainted: bool


def _is_tainted(taint: TaintSource | bool) -> bool:
    """Resolve whether a taint source or flag represents untrusted input.

    Fails closed (returns ``True``) for any unrecognized taint value.
    """
    if isinstance(taint, bool):
        return taint
    if isinstance(taint, TaintSource):
        return taint in _UNTRUSTED_TAINT_SOURCES
    if isinstance(taint, str):
        try:
            parsed = TaintSource(taint)
        except ValueError:
            return True
        return parsed in _UNTRUSTED_TAINT_SOURCES
    return True


def strip_llm_confirm(args: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a shallow copy of ``args`` with any LLM-supplied ``confirm`` removed."""
    if args is None:
        return {}
    return {key: value for key, value in args.items() if key != "confirm"}


def resolve_effective_tier(
    tool_name: str,
    tier: int,
    args: Mapping[str, Any] | None = None,
) -> int:
    """Resolve argument-level tier overrides for a tool invocation."""
    name = tool_name.strip().lower()
    clean_args = args or {}

    if name in _ALWAYS_CONFIRM_TOOLS:
        return 2
    if name == "system_power":
        action = str(clean_args.get("action", "")).strip().lower()
        return 1 if action == "lock" else 2
    if name == "move_file":
        return 2 if bool(clean_args.get("overwrite", False)) else tier
    return tier


def _parse_permission_list(
    perms: str | Collection[str],
    label: str,
) -> tuple[tuple[str, ...] | None, str]:
    """Validate and normalize permission names into a tuple, failing closed."""
    if isinstance(perms, str):
        stripped = perms.strip()
        if not stripped:
            return None, f"Invalid empty {label} permission."
        return (stripped,), ""
    if isinstance(perms, (bytes, bytearray, Mapping)) or not isinstance(perms, Collection):
        return None, f"Invalid {label} permissions."
    normalized: list[str] = []
    for item in perms:
        if not isinstance(item, str) or not item.strip():
            return None, f"Invalid {label} permission entry."
        normalized.append(item.strip())
    return tuple(normalized), ""


def check_plugin_permissions(
    required_permissions: str | Collection[str] | None,
    granted_permissions: Collection[str] | None,
) -> tuple[bool, str]:
    """Verify that all required plugin permissions are declared in ``granted_permissions``."""
    if required_permissions is None:
        return True, ""

    req_tuple, req_err = _parse_permission_list(required_permissions, "required plugin")
    if req_tuple is None:
        return False, req_err
    if not req_tuple:
        return True, ""

    if granted_permissions is None:
        return (
            False,
            f"Plugin permissions not provided; missing {', '.join(sorted(set(req_tuple)))}.",
        )

    granted_tuple, granted_err = _parse_permission_list(granted_permissions, "granted plugin")
    if granted_tuple is None:
        return False, granted_err

    unknown = sorted({p for p in req_tuple if p not in ALLOWED_PLUGIN_PERMISSIONS})
    if unknown:
        return False, f"Unknown plugin permission(s): {', '.join(unknown)}."

    granted_set = set(granted_tuple)
    missing = sorted({p for p in req_tuple if p not in granted_set})
    if missing:
        return False, f"Plugin lacks required permission(s): {', '.join(missing)}."

    return True, ""


def decide(
    tool_name: str,
    tier: int,
    group: str,
    args: Mapping[str, Any] | None = None,
    taint: TaintSource | bool = TaintSource.NONE,
    confirmed: bool = False,
    plugin_permissions: Collection[str] | None = None,
    required_permissions: str | Collection[str] | None = None,
) -> PolicyDecision:
    """Evaluate whether a tool call is allowed under Beyond's tier and taint policy.

    Any LLM-supplied ``args["confirm"]`` is stripped and ignored; only the
    code-controlled ``confirmed`` boolean may satisfy a confirmation gate.
    """
    clean_args = strip_llm_confirm(args)
    tainted = _is_tainted(taint)
    is_confirmed = confirmed is True

    if not isinstance(tool_name, str) or not tool_name.strip():
        return PolicyDecision(
            allowed=False,
            require_confirm=False,
            tier=-1,
            reason="Invalid or empty tool_name.",
            tainted=tainted,
        )

    if not isinstance(group, str) or not group.strip():
        return PolicyDecision(
            allowed=False,
            require_confirm=False,
            tier=-1,
            reason=f"Invalid or empty group for tool {tool_name!r}.",
            tainted=tainted,
        )

    if isinstance(tier, bool) or not isinstance(tier, int) or tier not in _VALID_TIERS:
        safe_tier = tier if isinstance(tier, int) and not isinstance(tier, bool) else -1
        return PolicyDecision(
            allowed=False,
            require_confirm=False,
            tier=safe_tier,
            reason=f"Unknown or invalid tier {tier!r} for tool {tool_name!r}.",
            tainted=tainted,
        )

    eff_tier = resolve_effective_tier(tool_name, tier, clean_args)

    eff_required: str | Collection[str] | None = required_permissions
    if eff_required is None and plugin_permissions is not None:
        clean_group = group.strip()
        if clean_group in ALLOWED_PLUGIN_PERMISSIONS:
            eff_required = (clean_group,)

    if eff_required is not None:
        perm_ok, perm_reason = check_plugin_permissions(eff_required, plugin_permissions)
        if not perm_ok:
            return PolicyDecision(
                allowed=False,
                require_confirm=False,
                tier=eff_tier,
                reason=perm_reason,
                tainted=tainted,
            )

    if eff_tier == 0:
        return PolicyDecision(
            allowed=True,
            require_confirm=False,
            tier=0,
            reason=f"Tier 0 read/search tool {tool_name!r} in group {group!r} allowed.",
            tainted=tainted,
        )

    if eff_tier == 1:
        if tainted and not is_confirmed:
            return PolicyDecision(
                allowed=False,
                require_confirm=True,
                tier=1,
                reason=(
                    f"Tier 1 tool {tool_name!r} escalated to confirmation "
                    "due to untrusted taint."
                ),
                tainted=True,
            )
        reason = (
            f"Tier 1 tool {tool_name!r} allowed with explicit confirmation."
            if tainted and is_confirmed
            else f"Tier 1 reversible tool {tool_name!r} allowed."
        )
        return PolicyDecision(
            allowed=True,
            require_confirm=False,
            tier=1,
            reason=reason,
            tainted=tainted,
        )

    # eff_tier == 2
    if is_confirmed:
        return PolicyDecision(
            allowed=True,
            require_confirm=False,
            tier=2,
            reason=f"Tier 2 tool {tool_name!r} allowed with explicit confirmation.",
            tainted=tainted,
        )

    return PolicyDecision(
        allowed=False,
        require_confirm=True,
        tier=2,
        reason=f"Tier 2 tool {tool_name!r} requires explicit user confirmation.",
        tainted=tainted,
    )
