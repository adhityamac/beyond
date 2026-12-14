"""Tool metadata decorator and policy-checked ToolDispatcher."""

from __future__ import annotations

import concurrent.futures
import inspect
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from beyond.core.events import EventBus, ToolExecuted
from beyond.core.types import ToolResult

_VALID_TIERS = (0, 1, 2)
_META_ATTR = "_tool_meta"


@dataclass(frozen=True, slots=True)
class ToolMeta:
    """Metadata attached to a Beyond tool function via ``@tool``."""

    name: str
    tier: int
    group: str
    timeout: float


def tool(
    tier: int,
    group: str,
    timeout: float = 10.0,
    name: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Attach validated :class:`ToolMeta` to a tool callable without altering it."""
    if isinstance(tier, bool) or tier not in _VALID_TIERS:
        raise ValueError(f"tier must be one of {_VALID_TIERS}, got {tier!r}")
    if not isinstance(group, str) or not group.strip():
        raise ValueError("group must be a non-empty string")
    if isinstance(timeout, bool) or timeout <= 0:
        raise ValueError(f"timeout must be > 0, got {timeout!r}")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("name must be a non-empty string when provided")

    clean_group = group.strip()
    clean_timeout = float(timeout)

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name.strip() if name is not None else fn.__name__
        meta = ToolMeta(
            name=tool_name,
            tier=tier,
            group=clean_group,
            timeout=clean_timeout,
        )
        setattr(fn, _META_ATTR, meta)
        return fn

    return decorator


def get_tool_meta(fn: Callable[..., Any]) -> ToolMeta | None:
    """Return the :class:`ToolMeta` attached to ``fn``, or ``None``."""
    meta = getattr(fn, _META_ATTR, None)
    return meta if isinstance(meta, ToolMeta) else None


def _call_with_accepted_kwargs(
    fn: Callable[..., Any],
    positional: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Invoke ``fn`` passing only keyword arguments its signature accepts."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*positional)

    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return fn(*positional, **kwargs)

    accepted = {k: v for k, v in kwargs.items() if k in params}
    return fn(*positional, **accepted)


class ToolDispatcher:
    """Dispatches tool calls with argument sanitization, policy, timeout, and audit."""

    def __init__(
        self,
        tools: Mapping[str, Callable[..., Any]],
        policy_fn: Callable[..., Any] | None = None,
        audit_fn: Callable[..., Any] | None = None,
        bus: EventBus | None = None,
        default_timeout: float = 10.0,
    ) -> None:
        self._tools: dict[str, Callable[..., Any]] = dict(tools)
        self._policy_fn = policy_fn
        self._audit_fn = audit_fn
        self._bus = bus
        self._default_timeout = float(default_timeout)

    def dispatch(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        taint: Any = None,
        confirmed: bool = False,
    ) -> ToolResult:
        """Validate, policy-check, execute, and record a single tool call."""
        started = time.monotonic()
        fn = self._tools.get(tool_name)
        if fn is None:
            result = ToolResult(
                name=tool_name,
                ok=False,
                output=f"Unknown tool: {tool_name}",
            )
            self._record(tool_name, "unknown", "unknown", result, started)
            return result

        clean_args = {k: v for k, v in (args or {}).items() if k != "confirm"}
        meta = get_tool_meta(fn)
        tier_str = str(meta.tier) if meta is not None else "unknown"
        timeout = meta.timeout if meta is not None else self._default_timeout

        decision, block_result = self._check_policy(
            tool_name=tool_name,
            clean_args=clean_args,
            meta=meta,
            taint=taint,
            confirmed=confirmed,
        )
        if block_result is not None:
            self._record(tool_name, tier_str, decision, block_result, started)
            return block_result

        decision, result = self._execute_with_timeout(fn, tool_name, clean_args, timeout)
        self._record(tool_name, tier_str, decision, result, started)
        return result

    def _check_policy(
        self,
        *,
        tool_name: str,
        clean_args: dict[str, Any],
        meta: ToolMeta | None,
        taint: Any,
        confirmed: bool,
    ) -> tuple[str, ToolResult | None]:
        if self._policy_fn is None:
            if meta is not None and meta.tier == 2 and not confirmed:
                return (
                    "confirm_required",
                    ToolResult(
                        name=tool_name,
                        ok=False,
                        output=f"CONFIRM_REQUIRED: Confirmation required to run '{tool_name}'.",
                    ),
                )
            return "allow", None

        verdict = _call_with_accepted_kwargs(
            self._policy_fn,
            (tool_name, clean_args),
            {"meta": meta, "taint": taint, "confirmed": confirmed},
        )
        return self._interpret_policy_verdict(tool_name, verdict, confirmed)

    def _interpret_policy_verdict(
        self,
        tool_name: str,
        verdict: Any,
        confirmed: bool,
    ) -> tuple[str, ToolResult | None]:
        if verdict is None or verdict is True:
            return "allow", None

        if verdict is False:
            return (
                "deny",
                ToolResult(
                    name=tool_name,
                    ok=False,
                    output=f"Policy blocked tool '{tool_name}'.",
                ),
            )

        if isinstance(verdict, str):
            norm = verdict.strip().lower()
            if norm == "allow":
                return "allow", None
            if norm in ("confirm_required", "require_confirm"):
                if confirmed:
                    return "allow", None
                return (
                    "confirm_required",
                    ToolResult(
                        name=tool_name,
                        ok=False,
                        output=f"CONFIRM_REQUIRED: Confirmation required to run '{tool_name}'.",
                    ),
                )
            return (
                "deny",
                ToolResult(
                    name=tool_name,
                    ok=False,
                    output=f"Policy blocked tool '{tool_name}': {verdict}",
                ),
            )

        reason = str(getattr(verdict, "reason", "") or "")
        verdict_decision = str(getattr(verdict, "decision", "") or "").strip().lower()
        require_confirm = bool(
            getattr(verdict, "require_confirm", False)
            or verdict_decision in ("confirm_required", "require_confirm")
        )
        if require_confirm:
            if confirmed:
                return "allow", None
            msg = reason or f"Confirmation required to run '{tool_name}'."
            return (
                "confirm_required",
                ToolResult(name=tool_name, ok=False, output=f"CONFIRM_REQUIRED: {msg}"),
            )

        allowed = getattr(verdict, "allowed", True)
        if not allowed or verdict_decision in ("deny", "block"):
            msg = reason or f"Policy blocked tool '{tool_name}'."
            return "deny", ToolResult(name=tool_name, ok=False, output=msg)

        return "allow", None

    def _execute_with_timeout(
        self,
        fn: Callable[..., Any],
        tool_name: str,
        clean_args: dict[str, Any],
        timeout: float,
    ) -> tuple[str, ToolResult]:
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(fn, **clean_args)
        try:
            raw = future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            return (
                "timeout",
                ToolResult(
                    name=tool_name,
                    ok=False,
                    output=f"Tool '{tool_name}' timed out after {timeout:g}s.",
                ),
            )
        except Exception as exc:
            return (
                "error",
                ToolResult(
                    name=tool_name,
                    ok=False,
                    output=f"Tool '{tool_name}' failed: {exc}",
                ),
            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        if isinstance(raw, ToolResult):
            return ("allow" if raw.ok else "error"), raw
        output = "" if raw is None else str(raw)
        return "allow", ToolResult(name=tool_name, ok=True, output=output)

    def _record(
        self,
        tool_name: str,
        tier: str,
        decision: str,
        result: ToolResult,
        started: float,
    ) -> None:
        duration_ms = int((time.monotonic() - started) * 1000)
        if self._audit_fn is not None:
            self._call_audit(tool_name, tier, decision, result, duration_ms)
        if self._bus is not None:
            self._bus.publish(
                ToolExecuted(
                    tool_name=tool_name,
                    tier=tier,
                    decision=decision,
                    ok=result.ok,
                )
            )

    def _call_audit(
        self,
        tool_name: str,
        tier: str,
        decision: str,
        result: ToolResult,
        duration_ms: int,
    ) -> None:
        payload = {
            "tool_name": tool_name,
            "tier": tier,
            "decision": decision,
            "ok": result.ok,
            "output": result.output,
            "duration_ms": duration_ms,
        }
        try:
            sig = inspect.signature(self._audit_fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_var_kw or any(k in params for k in payload):
                accepted = payload if has_var_kw else {k: v for k, v in payload.items() if k in params}
                self._audit_fn(**accepted)
                return
        except (TypeError, ValueError):
            pass
        self._audit_fn(payload)
