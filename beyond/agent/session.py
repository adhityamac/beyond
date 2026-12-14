"""High-level conversational turn session wrapping :class:`AgentLoop`."""

from __future__ import annotations

import datetime
import inspect
import time
from collections.abc import Callable, Mapping
from typing import Any

from beyond.agent._helpers import session_policy_bridge
from beyond.agent.drafts import DraftStore
from beyond.agent.guard import ExecutionGuard
from beyond.agent.loop import AgentLoop
from beyond.agent.prompts import build_system_prompt
from beyond.agent.router import select_tools
from beyond.core.events import (
    ConfirmationRequested,
    ConfirmationResolved,
    EventBus,
    TurnToken,
)
from beyond.fastpath import try_fastpath
from beyond.safety import ActionTier, classify_tool_tier, is_yes_confirmation, strip_llm_confirm
from beyond.tools.meta import ToolDispatcher

__all__ = ["AgentSession"]


class AgentSession:
    """Conversational turn orchestrator over :class:`AgentLoop`, Speaker, and Memory."""

    def __init__(
        self,
        llm: Any,
        config: Any,
        memory: Any,
        speaker: Any,
        tools: Mapping[str, Callable[..., Any]],
        *,
        tools_enabled: bool = True,
        think_off: bool = True,
        bus: EventBus | None = None,
        on_state: Callable[[str], None] | None = None,
        max_tool_rounds: int | None = None,
        policy_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.llm = llm
        self.config = config
        self.memory = memory
        self.speaker = speaker
        self.tools: dict[str, Callable[..., Any]] = dict(tools)
        self.tools_enabled = tools_enabled
        self.think_off = think_off
        self.bus = bus
        self.on_state = on_state
        resolved_rounds = (
            getattr(config, "max_tool_rounds", 10)
            if max_tool_rounds is None
            else max_tool_rounds
        )
        self.max_tool_rounds = max(1, int(resolved_rounds))
        self._pending_confirmation: tuple[str, dict[str, Any], float] | None = None
        self.drafts = DraftStore()
        self.dispatcher = ToolDispatcher(
            self.tools,
            policy_fn=policy_fn or session_policy_bridge,
            audit_fn=self._on_dispatch_audit,
            bus=bus,
        )
        self.guard = ExecutionGuard(max_rounds=self.max_tool_rounds)
        self.loop = AgentLoop(
            llm,
            self.dispatcher,
            guard=self.guard,
            bus=bus,
            max_rounds=self.max_tool_rounds,
            on_state=on_state,
            think=not think_off,
        )

    def _emit_state(self, state: str) -> None:
        if self.on_state is None:
            return
        try:
            self.on_state(state)
        except Exception:
            pass

    def _emit_event(self, event: Any) -> None:
        if self.bus is not None:
            self.bus.publish(event)

    def _audit(
        self,
        *,
        tool: str,
        args: dict[str, Any] | None,
        tier: str,
        decision: str,
        reason: str = "",
        result_summary: str = "",
    ) -> None:
        log_fn = getattr(self.memory, "log_audit", None)
        if not callable(log_fn):
            return
        if decision == "allow":
            decision = "denied" if "access denied" in output.lower() else "allowed"
        try:
            log_fn(
                tool=tool,
                args=args,
                tier=tier,
                decision=decision,
                reason=reason,
                result_summary=result_summary,
            )
        except Exception:
            pass

    def _on_dispatch_audit(
        self,
        tool_name: str,
        tier: str,
        decision: str,
        output: str,
        args: dict[str, Any] | None = None,
        **_: Any,
    ) -> None:
        log_fn = getattr(self.memory, "log_audit", None)
        if not callable(log_fn):
            return
        if decision == "allow":
            decision = "denied" if "access denied" in output.lower() else "allowed"
        try:
            log_fn(
                tool=tool_name,
                args=args or {},
                tier=tier,
                decision=decision,
                reason="",
                result_summary=output,
            )
        except Exception:
            pass

    def system_prompt(self, user_text: str = "") -> str:
        """Build the token-budgeted system prompt with relevant user memories."""
        top_k = getattr(self.config, "top_k_memories", 6)
        memories = self.memory.top_relevant(user_text, k=top_k)
        now = datetime.datetime.now().strftime("%A, %d %B %Y, %I:%M %p")
        name = getattr(self.config, "name", "Beyond")
        model = getattr(self.config, "model", "")
        extra = f"Current date and time: {now}"
        if model:
            extra += f"\nActive LLM model: {model}"
        return build_system_prompt(
            name=name,
            memories=memories,
            extra_instructions=extra,
        )

    def _handle_pending_confirmation(
        self, history: list[dict[str, Any]], user_text: str
    ) -> str:
        pending_name, pending_args, requested_at = self._pending_confirmation  # type: ignore[misc]
        self._pending_confirmation = None
        timeout_s = float(getattr(self.config, "confirm_timeout_s", 20.0))
        tier_val = classify_tool_tier(pending_name, pending_args).value
        approved = False
        if time.monotonic() - requested_at > timeout_s:
            reply = "Confirmation timed out. Action cancelled."
            self._audit(
                tool=pending_name,
                args=pending_args,
                tier=tier_val,
                decision="timeout",
                reason="confirmation timed out",
                result_summary=reply,
            )
        elif is_yes_confirmation(user_text):
            approved = True
            fn = self.tools.get(pending_name)
            if fn is None:
                reply = f"Unknown tool {pending_name}."
                decision, reason = "denied", "unknown tool"
            else:
                try:
                    sig = inspect.signature(fn)
                    call_args = (
                        {**pending_args, "confirm": True}
                        if "confirm" in sig.parameters
                        else dict(pending_args)
                    )
                    reply = str(fn(**call_args))
                    decision = "denied" if "access denied" in reply.lower() else "confirmed"
                    reason = "sandbox or policy denial" if decision == "denied" else "user confirmed"
                except Exception as exc:
                    reply = f"Tool error: {exc}"
                    decision, reason = "error", str(exc)
            self._audit(
                tool=pending_name,
                args=pending_args,
                tier=tier_val,
                decision=decision,
                reason=reason,
                result_summary=reply,
            )
        else:
            reply = "Cancelled."
            self._audit(
                tool=pending_name,
                args=pending_args,
                tier=tier_val,
                decision="cancelled",
                reason="user declined confirmation",
                result_summary=reply,
            )

        self._emit_event(ConfirmationResolved(tool_name=pending_name, approved=approved))
        return self._speak_reply(history, reply)

    def _speak_reply(self, history: list[dict[str, Any]], reply: str) -> str:
        self._emit_event(TurnToken(text=reply, role="assistant", done=True))
        self._emit_state("speaking")
        self.speaker.say(reply)
        self._emit_state("idle")
        history.append({"role": "assistant", "content": reply})
        return reply

    def _handle_pending_draft(self, history: list[dict[str, Any]], user_text: str) -> str:
        executed, reply, draft = self.drafts.try_resolve(user_text)
        if draft is not None:
            self._audit(tool=f"draft:{draft.kind}", args={"target": draft.target}, tier="confirm_required", decision="confirmed" if executed else "cancelled", reason="draft resolved", result_summary=reply)
        return self._speak_reply(history, reply)

    def think(self, history: list[dict[str, Any]], user_text: str) -> str:
        """Run one conversational turn through :class:`AgentLoop` and stream to Speaker."""
        gen_id = self.speaker.current_generation()
        history.append({"role": "user", "content": user_text})
        self._emit_event(TurnToken(text=user_text, role="user", done=True))

        if self._pending_confirmation is not None:
            return self._handle_pending_confirmation(history, user_text)
        if self.drafts.has_pending:
            return self._handle_pending_draft(history, user_text)

        apps_cfg = getattr(self.config, "apps", None)
        allowed_apps = apps_cfg.keys() if isinstance(apps_cfg, dict) else None
        fast = try_fastpath(user_text, self.tools, allowed_apps=allowed_apps)
        if fast is not None:
            self._audit(
                tool=fast.tool,
                args=fast.args,
                tier=ActionTier.SAFE_AUTO.value,
                decision="fastpath",
                reason="deterministic fast-path match",
                result_summary=fast.reply,
            )
            return self._speak_reply(history, fast.reply)

        routed_tools = select_tools(user_text, self.tools) if self.tools_enabled else []
        max_history = getattr(self.config, "max_history", 20)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt(user_text)}
        ] + history[-max_history:]

        def _on_confirm_required(name: str, args: dict[str, Any], _output: str) -> None:
            clean_args = strip_llm_confirm(args)
            self._pending_confirmation = (name, clean_args, time.monotonic())
            timeout_s = float(getattr(self.config, "confirm_timeout_s", 20.0))
            self._emit_event(
                ConfirmationRequested(
                    tool_name=name,
                    args_summary=", ".join(f"{k}={v}" for k, v in clean_args.items()) or "(no args)",
                    timeout_s=timeout_s,
                )
            )

        result = self.loop.run_turn(
            messages,
            tools=routed_tools,
            on_sentence=self.speaker.say,
            is_interrupted=lambda: self.speaker.is_interrupted(gen_id),
            abort_on_confirm=False,
            on_confirm_required=_on_confirm_required,
        )

        reply = result.text.strip()
        if not reply and not self.speaker.is_interrupted(gen_id):
            self._emit_state("speaking")
            self.speaker.say("Sorry, could you say that again?")
            self._emit_state("idle")

        self._emit_event(TurnToken(text="", role="assistant", done=True))
        history.append({"role": "assistant", "content": reply or "(no reply)"})
        return reply
