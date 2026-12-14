"""LLM orchestration, model selection, and capability detection for Beyond."""

from __future__ import annotations

import datetime
import json
import re
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import ollama

from beyond.core.events import (
    ConfirmationRequested,
    ConfirmationResolved,
    TurnToken,
)
from beyond.fastpath import try_fastpath
from beyond.router import select_tools
from beyond.safety import (
    ActionTier,
    classify_tool_tier,
    is_yes_confirmation,
    strip_llm_confirm,
)

try:
    from beyond.text import pop_sentences, visible_text
except ImportError:
    _SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")

    def pop_sentences(text: str, final: bool = False) -> tuple[list[str], str]:
        """Split off finished sentences; return (sentences, unfinished remainder)."""
        parts = _SENT_SPLIT.split(text)
        if final:
            return [p.strip() for p in parts if p.strip()], ""
        return [p.strip() for p in parts[:-1] if p.strip()], parts[-1]

    def visible_text(buf: str) -> str:
        """Hide <think>...</think> blocks (and half-arrived tags) from spoken output."""
        t = re.sub(r"<think>.*?</think>", "", buf, flags=re.S)
        if "</think>" in t:
            t = t.split("</think>", 1)[1]
        i = t.find("<think>")
        if i != -1:
            t = t[:i]
        m = re.search(r"<[^>]{0,7}$", t)
        return t[: m.start()] if m else t

__all__ = ["BeyondBrain", "detect_capabilities", "pick_model"]

DEFAULT_MODEL = "qwen35-abl-32k"
MAX_TOOL_ROUNDS = 10


def _extract_model_names(listed: Any) -> list[str]:
    """Extract model name strings from an ollama.list() response or mock."""
    models = getattr(listed, "models", None)
    if models is None and isinstance(listed, dict):
        models = listed.get("models", [])
    if models is None:
        models = listed or []
    names: list[str] = []
    for item in models:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and "model" in item:
            names.append(str(item["model"]))
        else:
            name = getattr(item, "model", None)
            if name is not None:
                names.append(str(name))
    return names


def pick_model(
    configured_model: str,
    explicit: bool = False,
    list_fn: Callable[[], Any] | None = None,
) -> str:
    """Resolve an installed Ollama model, falling back to any Qwen 3.5 variant."""
    fn = list_fn or ollama.list
    try:
        names = _extract_model_names(fn())
    except ConnectionError as exc:
        raise SystemExit(
            "Could not connect to Ollama. Make sure Ollama is running (try `ollama serve`)."
        ) from exc
    want = configured_model.strip() or DEFAULT_MODEL
    if want in names or f"{want}:latest" in names:
        return want
    if explicit:
        raise SystemExit(f"Model '{want}' not found. Installed: {names}")
    candidates = [n for n in names if re.search(r"qwen3[._-]?5", n, re.I)]
    if not candidates:
        raise SystemExit(
            f"No Qwen 3.5 model found. Installed: {names}\n"
            'Set one with:  $env:BEYOND_MODEL = "name"'
        )
    four_b = [n for n in candidates if re.search(r"4b", n, re.I)]
    return (four_b or candidates)[0]


def detect_capabilities(
    model: str,
    show_fn: Callable[[str], Any] | None = None,
) -> tuple[bool, bool]:
    """Return (tools_enabled, think_off_supported) for the given Ollama model."""
    fn = show_fn or ollama.show
    try:
        info = fn(model)
        raw_caps = (
            info.get("capabilities")
            if isinstance(info, dict)
            else getattr(info, "capabilities", None)
        )
        caps = list(raw_caps or [])
    except Exception:
        caps = []
    if not caps:
        return True, True
    return ("tools" in caps, "thinking" in caps)


def _extract_chunk_fields(chunk: Any) -> tuple[str, list[Any]]:
    """Extract (content, tool_calls) from an Ollama stream chunk or mock."""
    msg = chunk.get("message") if isinstance(chunk, dict) else getattr(chunk, "message", None)
    if msg is None:
        return "", []
    if isinstance(msg, dict):
        content = msg.get("content") or ""
        tool_calls = list(msg.get("tool_calls") or [])
    else:
        content = getattr(msg, "content", None) or ""
        tool_calls = list(getattr(msg, "tool_calls", None) or [])
    return str(content), tool_calls


def _parse_tool_call(call: Any) -> tuple[str, dict[str, Any]]:
    """Normalize a tool call object or dict into (function_name, arguments_dict)."""
    if isinstance(call, dict):
        fn_obj = call.get("function") or {}
        name = str(fn_obj.get("name", ""))
        raw_args = fn_obj.get("arguments")
    else:
        fn_obj = getattr(call, "function", None)
        name = str(getattr(fn_obj, "name", "") if fn_obj is not None else "")
        raw_args = getattr(fn_obj, "arguments", None) if fn_obj is not None else None

    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            args = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            args = {}
    elif isinstance(raw_args, Mapping):
        args = dict(raw_args)
    else:
        args = {}
    return name, args


class BeyondBrain:
    """Streams LLM responses into Speaker and executes tool calls across turns."""

    def __init__(
        self,
        config: Any,
        memory: Any,
        speaker: Any,
        tools: Mapping[str, Callable[..., Any]],
        tools_enabled: bool = True,
        think_off: bool = True,
        chat_fn: Callable[..., Any] | None = None,
        on_state: Callable[[str], None] | None = None,
        max_tool_rounds: int | None = None,
        on_event: Callable[[Any], None] | None = None,
    ) -> None:
        self.config = config
        self.memory = memory
        self.speaker = speaker
        self.tools: dict[str, Callable[..., Any]] = dict(tools)
        self.tools_enabled = tools_enabled
        self.think_off = think_off
        self.chat_fn = chat_fn or ollama.chat
        self.on_state = on_state
        self.on_event = on_event
        resolved_rounds = (
            getattr(config, "max_tool_rounds", MAX_TOOL_ROUNDS)
            if max_tool_rounds is None
            else max_tool_rounds
        )
        self.max_tool_rounds = max(1, int(resolved_rounds))
        self._pending_confirmation: tuple[str, dict[str, Any], float] | None = None

    def _emit_state(self, state: str) -> None:
        """Emit a UI/status state transition safely."""
        if self.on_state is None:
            return
        try:
            self.on_state(state)
        except Exception:
            pass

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
        """Record a tool attempt to MemoryStore.audit if supported."""
        log_fn = getattr(self.memory, "log_audit", None)
        if not callable(log_fn):
            return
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

    def _emit_event(self, event: Any) -> None:
        """Emit a structured event to the optional event callback safely."""
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception:
            pass

    def system_prompt(self, user_text: str = "") -> str:
        """Build the spoken-assistant system prompt with relevant user memories."""
        top_k = getattr(self.config, "top_k_memories", 6)
        memories = self.memory.top_relevant(user_text, k=top_k)
        facts = "\n".join(f"- {fact}" for fact in memories) or "- (nothing yet)"
        now = datetime.datetime.now().strftime("%A, %d %B %Y, %I:%M %p")
        name = getattr(self.config, "name", "Beyond")
        return (
            f"You are {name}, the user's personal voice assistant living on their Windows laptop. "
            "Personality: talk like a real, sharp, witty friend—warm, natural, and concise, "
            "never robotic, stiff, or overly formal.\n"
            "Your replies are spoken aloud: one or two short sentences, no markdown, no lists, "
            "no emojis, never read out URLs or file paths.\n"
            "Use tools only when genuinely needed. When calling a tool, call it immediately "
            "with NO introductory text. Only speak a brief 1-2 sentence confirmation after the tool "
            "result arrives. Only say you did something if a tool result confirms it.\n"
            "Only call remember when the user explicitly asks you to remember something or shares "
            "a clear, lasting personal fact (like their name, job, or preference). Never save "
            "casual chat or remarks about talking, and never say 'saved to memory' or 'jotted down'.\n"
            "For multi-step tasks, execute safe steps in sequence; if any tool returns "
            "CONFIRM_REQUIRED, stop and ask the user for confirmation before retrying with "
            "confirm=True.\n\n"
            f"What you know about the user:\n{facts}\n\nCurrent date and time: {now}"
        )

    def _llm_stream(
        self,
        messages: list[dict[str, Any]],
        selected_tools: list[Callable[..., Any]] | None = None,
    ) -> Iterator[Any]:
        """Yield streaming chunks from chat_fn, falling back if think=False fails."""
        kw: dict[str, Any] = {
            "model": getattr(self.config, "model", DEFAULT_MODEL),
            "messages": messages,
            "stream": True,
            "keep_alive": getattr(self.config, "keep_alive", "20m"),
            "options": {
                "num_ctx": getattr(self.config, "num_ctx", 32768),
                "temperature": 0.7,
            },
        }
        active_tools = selected_tools if selected_tools is not None else list(self.tools.values())
        if self.tools_enabled and active_tools:
            kw["tools"] = active_tools
        if self.think_off:
            kw["think"] = False
        try:
            yield from self.chat_fn(**kw)
        except ollama.ResponseError as exc:
            if self.think_off and "think" in str(exc).lower():
                self.think_off = False
                kw.pop("think", None)
                yield from self.chat_fn(**kw)
            else:
                raise

    def think(self, history: list[dict[str, Any]], user_text: str) -> str:
        """Stream the model's reply into the speaker, running tools as requested."""
        gen_id = self.speaker.current_generation()
        history.append({"role": "user", "content": user_text})
        self._emit_event(TurnToken(text=user_text, role="user", done=True))

        if self._pending_confirmation is not None:
            pending_name, pending_args, requested_at = self._pending_confirmation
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
                try:
                    result = (
                        fn(**{**pending_args, "confirm": True})
                        if fn
                        else f"Unknown tool {pending_name}."
                    )
                    res_str = str(result)
                    decision = "denied" if "access denied" in res_str.lower() else "confirmed"
                    reason = (
                        "sandbox or policy denial" if decision == "denied" else "user confirmed"
                    )
                except Exception as exc:
                    result = f"Tool error: {exc}"
                    res_str = str(result)
                    decision = "error"
                    reason = str(exc)
                print(f"  [tool:confirmed] {pending_name}({pending_args}) -> {result}")
                reply = res_str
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
            self._emit_event(TurnToken(text=reply, role="assistant", done=True))
            self._emit_state("speaking")
            self.speaker.say(reply)
            self._emit_state("idle")
            history.append({"role": "assistant", "content": reply})
            return reply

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
            self._emit_event(TurnToken(text=fast.reply, role="assistant", done=True))
            self._emit_state("speaking")
            self.speaker.say(fast.reply)
            self._emit_state("idle")
            history.append({"role": "assistant", "content": fast.reply})
            return fast.reply

        routed_tools = select_tools(user_text, self.tools)
        max_history = getattr(self.config, "max_history", 20)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt(user_text)}
        ] + history[-max_history:]
        final_text = ""
        last_state: str | None = None

        def set_state(state: str) -> None:
            nonlocal last_state
            if state != last_state:
                last_state = state
                self._emit_state(state)

        set_state("thinking")
        try:
            for _ in range(self.max_tool_rounds):
                set_state("thinking")
                buf = ""
                done_upto = 0
                streamed_upto = 0
                calls: list[Any] = []

                for chunk in self._llm_stream(messages, selected_tools=routed_tools):
                    if self.speaker.is_interrupted(gen_id):
                        break
                    content, tool_calls = _extract_chunk_fields(chunk)
                    if content:
                        buf += content
                        vis = visible_text(buf)
                        if len(vis) > streamed_upto:
                            self._emit_event(
                                TurnToken(text=vis[streamed_upto:], role="assistant", done=False)
                            )
                            streamed_upto = len(vis)
                        sents, rest = pop_sentences(vis[done_upto:])
                        for sentence in sents:
                            if self.speaker.is_interrupted(gen_id):
                                break
                            set_state("speaking")
                            self.speaker.say(sentence)
                        done_upto = len(vis) - len(rest)
                    if tool_calls:
                        calls.extend(tool_calls)

                vis = visible_text(buf)
                if not self.speaker.is_interrupted(gen_id):
                    for sentence in pop_sentences(vis[done_upto:], final=True)[0]:
                        if self.speaker.is_interrupted(gen_id):
                            break
                        set_state("speaking")
                        self.speaker.say(sentence)
                final_text += vis
                if not calls or self.speaker.is_interrupted(gen_id):
                    break

                parsed_calls = [_parse_tool_call(call) for call in calls]
                messages.append(
                    {
                        "role": "assistant",
                        "content": vis,
                        "tool_calls": [
                            {"function": {"name": name, "arguments": args}}
                            for name, args in parsed_calls
                        ],
                    }
                )
                for name, args in parsed_calls:
                    if self.speaker.is_interrupted(gen_id):
                        break
                    clean_args = strip_llm_confirm(args)
                    tier = classify_tool_tier(name, clean_args)
                    if tier == ActionTier.CONFIRM_REQUIRED:
                        self._pending_confirmation = (name, clean_args, time.monotonic())
                        timeout_s = float(getattr(self.config, "confirm_timeout_s", 20.0))
                        self._emit_event(
                            ConfirmationRequested(
                                tool_name=name,
                                args_summary=", ".join(f"{k}={v}" for k, v in clean_args.items()) or "(no args)",
                                timeout_s=timeout_s,
                            )
                        )
                        result = (
                            f"CONFIRM_REQUIRED: Ask the user to confirm {name} "
                            f"with {clean_args}. Do not retry until the user says yes."
                        )
                        self._audit(
                            tool=name,
                            args=clean_args,
                            tier=tier.value,
                            decision="confirm_required",
                            reason="awaiting user confirmation",
                            result_summary=str(result),
                        )
                    else:
                        fn = self.tools.get(name)
                        try:
                            result = fn(**clean_args) if fn else f"Unknown tool {name}."
                            res_str = str(result)
                            if not fn:
                                decision, reason = "denied", "unknown tool"
                            elif "access denied" in res_str.lower():
                                decision, reason = "denied", "sandbox or policy denial"
                            else:
                                decision, reason = "allowed", ""
                        except Exception as exc:  # a failing tool must not crash the assistant
                            result = f"Tool error: {exc}"
                            res_str = str(result)
                            decision, reason = "error", str(exc)
                        self._audit(
                            tool=name,
                            args=clean_args,
                            tier=tier.value,
                            decision=decision,
                            reason=reason,
                            result_summary=res_str,
                        )
                    print(f"  [tool] {name}({clean_args}) -> {result}")
                    messages.append(
                        {"role": "tool", "tool_name": name, "content": str(result)}
                    )
                if self.speaker.is_interrupted(gen_id):
                    break

            if not final_text.strip() and not self.speaker.is_interrupted(gen_id):
                set_state("speaking")
                self.speaker.say("Sorry, could you say that again?")

            visible_reply = final_text.strip()
            self._emit_event(TurnToken(text="", role="assistant", done=True))
            history.append({"role": "assistant", "content": visible_reply or "(no reply)"})
            return visible_reply
        finally:
            set_state("idle")
