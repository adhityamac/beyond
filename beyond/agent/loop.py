"""Plan -> Act -> Observe -> Verify agent execution loop."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from beyond.agent._helpers import (
    interpret_guard_verdict,
    last_user_text,
    parse_llm_response,
    to_core_messages,
    tool_meta_map,
)
from beyond.core.events import EventBus, TurnCompleted, TurnToken
from beyond.core.policy import TaintSource
from beyond.core.text import pop_sentences, visible_text
from beyond.core.types import ToolCall, ToolResult
from beyond.safety.injection import wrap_tool_output
from beyond.tools.meta import ToolDispatcher, ToolMeta

__all__ = ["AgentLoop", "TurnResult"]

_DEFAULT_MAX_ROUNDS = 10


@dataclass(frozen=True, slots=True)
class TurnResult:
    """Immutable outcome of a single :class:`AgentLoop` turn."""

    text: str
    tool_results: tuple[ToolResult, ...]
    rounds: int
    tainted: bool
    aborted_reason: str | None = None


class AgentLoop:
    """Bounded Plan -> Act -> Observe -> Verify loop over an LLM and ToolDispatcher."""

    def __init__(
        self,
        llm: Any,
        dispatcher: ToolDispatcher,
        guard: Any = None,
        bus: EventBus | None = None,
        *,
        max_rounds: int = _DEFAULT_MAX_ROUNDS,
        on_sentence: Callable[[str], Any] | None = None,
        is_interrupted: Callable[[], bool] | None = None,
        on_state: Callable[[str], None] | None = None,
        think: bool = False,
    ) -> None:
        self._llm = llm
        self._dispatcher = dispatcher
        self._guard = guard
        self._bus = bus
        self._max_rounds = max(1, int(max_rounds))
        self._on_sentence = on_sentence
        self._is_interrupted = is_interrupted
        self._on_state = on_state
        self._think = think

    def _emit_state(self, state: str, last_state: list[str | None]) -> None:
        if self._on_state is None or last_state[0] == state:
            return
        last_state[0] = state
        try:
            self._on_state(state)
        except Exception:
            pass

    def _emit_sentences(
        self,
        sentences: Sequence[str],
        on_sentence: Callable[[str], Any] | None,
        is_interrupted: Callable[[], bool] | None,
        last_state: list[str | None],
    ) -> None:
        if on_sentence is None:
            return
        for sentence in sentences:
            if is_interrupted is not None and is_interrupted():
                break
            self._emit_state("speaking", last_state)
            on_sentence(sentence)

    def _call_llm(
        self,
        history: list[dict[str, Any]],
        tools: Sequence[Callable[..., Any]],
        *,
        on_sentence: Callable[[str], Any] | None,
        is_interrupted: Callable[[], bool] | None,
        last_state: list[str | None],
    ) -> tuple[str, tuple[ToolCall, ...]]:
        """Invoke the configured LLM using ``.chat``, callable, or ``.stream``."""
        tool_list = list(tools)
        chat_fn = getattr(self._llm, "chat", None)
        if callable(chat_fn) or callable(self._llm):
            raw = chat_fn(history, tools=tool_list) if callable(chat_fn) else self._llm(history, tools=tool_list)
            text, calls = parse_llm_response(raw)
            vis = visible_text(text)
            if vis:
                self._emit_sentences(pop_sentences(vis, final=True)[0], on_sentence, is_interrupted, last_state)
            return vis, calls

        stream_fn = getattr(self._llm, "stream", None)
        if not callable(stream_fn):
            raise TypeError("llm must be callable or provide .chat() / .stream()")

        buf, done_upto, streamed_upto = "", 0, 0
        calls: list[ToolCall] = []
        for chunk in stream_fn(to_core_messages(history), tools=tool_list or None, think=self._think):
            if is_interrupted is not None and is_interrupted():
                break
            chunk_text, chunk_calls = parse_llm_response(chunk)
            if chunk_text:
                buf += chunk_text
                vis = visible_text(buf)
                if self._bus is not None and len(vis) > streamed_upto:
                    self._bus.publish(TurnToken(text=vis[streamed_upto:], role="assistant", done=False))
                    streamed_upto = len(vis)
                if on_sentence is not None:
                    sents, rest = pop_sentences(vis[done_upto:])
                    self._emit_sentences(sents, on_sentence, is_interrupted, last_state)
                    done_upto = len(vis) - len(rest)
            if chunk_calls:
                calls.extend(chunk_calls)
        vis = visible_text(buf)
        if on_sentence is not None and not (is_interrupted is not None and is_interrupted()):
            self._emit_sentences(pop_sentences(vis[done_upto:], final=True)[0], on_sentence, is_interrupted, last_state)
        return vis, tuple(calls)

    def _update_taint(self, current: TaintSource, meta: ToolMeta | None, result: ToolResult) -> TaintSource:
        """Escalate turn taint when an executed tool is untrusted or in web/mcp."""
        if not result.ok and not result.untrusted:
            return current
        if meta is not None:
            if meta.group == "mcp":
                return TaintSource.MCP
            if meta.group == "web":
                return TaintSource.WEB
        if result.untrusted and current == TaintSource.NONE:
            return TaintSource.WEB
        return current

    def _finish(
        self,
        *,
        user_text: str,
        text: str,
        tool_results: list[ToolResult],
        rounds: int,
        taint: TaintSource,
        started: float,
        aborted_reason: str | None = None,
    ) -> TurnResult:
        """Build :class:`TurnResult` and publish :class:`TurnCompleted`."""
        result = TurnResult(
            text=text,
            tool_results=tuple(tool_results),
            rounds=rounds,
            tainted=taint != TaintSource.NONE,
            aborted_reason=aborted_reason,
        )
        if self._bus is not None:
            self._bus.publish(
                TurnCompleted(
                    user_text=user_text,
                    reply_text=result.text,
                    tools_n=len(tool_results),
                    total_ms=int((time.monotonic() - started) * 1000),
                )
            )
        return result

    def run_turn(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[Callable[..., Any]] = (),
        *,
        confirmed: bool = False,
        on_sentence: Callable[[str], Any] | None = None,
        is_interrupted: Callable[[], bool] | None = None,
        abort_on_confirm: bool = True,
        on_confirm_required: Callable[[str, dict[str, Any], str], None] | None = None,
    ) -> TurnResult:
        """Execute a single user turn through Plan -> Act -> Observe -> Verify."""
        started = time.monotonic()
        history = [dict(m) for m in messages]
        user_text = last_user_text(history)
        meta_map = tool_meta_map(tools, self._dispatcher)
        tool_results: list[ToolResult] = []
        reply_parts: list[str] = []
        taint = TaintSource.NONE
        rounds = 0
        sent_cb = on_sentence or self._on_sentence
        int_cb = is_interrupted or self._is_interrupted
        last_state: list[str | None] = [None]

        if self._guard is not None and hasattr(self._guard, "begin_turn"):
            self._guard.begin_turn()

        try:
            for round_idx in range(self._max_rounds):
                self._emit_state("thinking", last_state)
                if self._guard is not None and hasattr(self._guard, "check_round"):
                    allowed, reason = interpret_guard_verdict(
                        self._guard.check_round(round_idx), f"Guard aborted at round {round_idx}."
                    )
                    if not allowed:
                        return self._finish(
                            user_text=user_text, text=reason, tool_results=tool_results,
                            rounds=rounds, taint=taint, started=started, aborted_reason=reason,
                        )

                rounds += 1
                text, tool_calls = self._call_llm(
                    history, tools, on_sentence=sent_cb, is_interrupted=int_cb, last_state=last_state
                )
                if text.strip():
                    reply_parts.append(text.strip())
                if not tool_calls or (int_cb is not None and int_cb()):
                    combined = " ".join(reply_parts) if reply_parts else text
                    return self._finish(
                        user_text=user_text, text=combined, tool_results=tool_results,
                        rounds=rounds, taint=taint, started=started,
                    )

                history.append({
                    "role": "assistant",
                    "content": text,
                    "tool_calls": [{"name": tc.name, "arguments": dict(tc.arguments)} for tc in tool_calls],
                })

                for tc in tool_calls:
                    if int_cb is not None and int_cb():
                        break
                    if self._guard is not None and hasattr(self._guard, "check_tool_call"):
                        allowed, reason = interpret_guard_verdict(
                            self._guard.check_tool_call(tc.name, tc.arguments),
                            f"Guard blocked tool call '{tc.name}'.",
                        )
                        if not allowed:
                            user_msg = reason
                            if "repeat-call" in reason.lower() and tool_results and tool_results[-1].ok:
                                user_msg = tool_results[-1].output
                            return self._finish(
                                user_text=user_text, text=user_msg, tool_results=tool_results,
                                rounds=rounds, taint=taint, started=started, aborted_reason=reason,
                            )

                    result = self._dispatcher.dispatch(tc.name, tc.arguments, taint=taint, confirmed=confirmed)
                    tool_results.append(result)
                    taint = self._update_taint(taint, meta_map.get(tc.name), result)

                    if not result.ok and result.output.startswith("CONFIRM_REQUIRED:"):
                        if abort_on_confirm:
                            return self._finish(
                                user_text=user_text, text=result.output, tool_results=tool_results,
                                rounds=rounds, taint=taint, started=started, aborted_reason="confirm_required",
                            )
                        if on_confirm_required is not None:
                            on_confirm_required(tc.name, dict(tc.arguments), result.output)

                    is_untrusted = taint != TaintSource.NONE
                    tool_content = (
                        wrap_tool_output(
                            tc.name,
                            result.output,
                            success=result.ok,
                            untrusted=True,
                        )
                        if is_untrusted
                        else result.output
                    )
                    history.append({"role": "tool", "tool_name": tc.name, "content": tool_content})

            return self._finish(
                user_text=user_text,
                text=" ".join(reply_parts) if reply_parts else f"Aborted after reaching max rounds ({self._max_rounds}).",
                tool_results=tool_results,
                rounds=rounds,
                taint=taint,
                started=started,
                aborted_reason="max_rounds",
            )
        finally:
            self._emit_state("idle", last_state)
