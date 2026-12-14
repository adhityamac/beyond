"""Model selection, capability detection, and compatibility facade for Beyond."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import re
from typing import Any

import ollama

from beyond.agent._helpers import parse_tool_call
from beyond.agent.session import AgentSession
from beyond.core.events import EventBus
from beyond.core.types import LLMChunk, Message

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


class _ChatFnLLM:
    """Adapts a legacy ``chat_fn`` callable into the ``ports.LLM`` protocol."""

    def __init__(self, brain: BeyondBrain) -> None:
        self._brain = brain

    def stream(
        self,
        messages: list[Message],
        tools: list[Any] | None = None,
        *,
        think: bool = False,
    ) -> Iterator[LLMChunk]:
        serialized = [
            {
                "role": m.role,
                "content": m.content,
                **({"tool_name": m.tool_name} if m.tool_name else {}),
                **(
                    {
                        "tool_calls": [
                            {"function": {"name": tc.name, "arguments": tc.arguments}}
                            for tc in m.tool_calls
                        ]
                    }
                    if m.tool_calls
                    else {}
                ),
            }
            for m in messages
        ]
        kw: dict[str, Any] = {
            "model": getattr(self._brain.config, "model", DEFAULT_MODEL),
            "messages": serialized,
            "stream": True,
            "keep_alive": getattr(self._brain.config, "keep_alive", "20m"),
            "options": {"num_ctx": 8192, "temperature": 0.7},
        }
        if self._brain.tools_enabled and tools:
            kw["tools"] = tools
        if self._brain.think_off:
            kw["think"] = False
        try:
            raw_stream = self._brain.chat_fn(**kw)
        except ollama.ResponseError as exc:
            if self._brain.think_off and "think" in str(exc).lower():
                self._brain.think_off = False
                kw.pop("think", None)
                raw_stream = self._brain.chat_fn(**kw)
            else:
                raise
        for chunk in raw_stream:
            msg = chunk.get("message") if isinstance(chunk, dict) else getattr(chunk, "message", None)
            if msg is None:
                continue
            content = msg.get("content") or "" if isinstance(msg, dict) else getattr(msg, "content", None) or ""
            raw_calls = list(msg.get("tool_calls") or []) if isinstance(msg, dict) else list(getattr(msg, "tool_calls", None) or [])
            yield LLMChunk(
                content=str(content),
                tool_calls=tuple(parse_tool_call(tc) for tc in raw_calls),
            )


class BeyondBrain:
    """Compatibility facade delegating turn execution to :class:`AgentSession` and :class:`AgentLoop`."""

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
        bus: EventBus | None = None
        if on_event is not None:
            bus = EventBus()
            bus.subscribe(object, on_event)
        self._session = AgentSession(
            _ChatFnLLM(self),
            config=config,
            memory=memory,
            speaker=speaker,
            tools=self.tools,
            tools_enabled=tools_enabled,
            think_off=think_off,
            bus=bus,
            on_state=on_state,
            max_tool_rounds=max_tool_rounds,
        )
        self.max_tool_rounds = self._session.max_tool_rounds

    @property
    def _pending_confirmation(self) -> tuple[str, dict[str, Any], float] | None:
        return self._session._pending_confirmation

    @_pending_confirmation.setter
    def _pending_confirmation(self, value: tuple[str, dict[str, Any], float] | None) -> None:
        self._session._pending_confirmation = value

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
        return self._session.system_prompt(user_text)

    def think(self, history: list[dict[str, Any]], user_text: str) -> str:
        """Run one conversational turn via :class:`AgentSession`."""
        return self._session.think(history, user_text)
