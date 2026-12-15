"""Deterministic zero-LLM fast-path for unambiguous, low-risk local commands."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
import inspect
import re
from typing import Any

from beyond.safety import ActionTier, classify_tool_tier

__all__ = ["FastPathResult", "normalize_command", "try_fastpath"]

_TRAILING_PUNCT_RE = re.compile(r"[?.!,;:]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")

_TIME_RE = re.compile(
    r"^(?:what(?:'s| is)?\s+(?:the\s+)?(?:current\s+)?time(?:\s+now|\s+is\s+it)?|"
    r"what\s+time\s+is\s+it(?:\s+now)?|"
    r"tell\s+me\s+the\s+time|"
    r"current\s+time)$"
)
_DATE_RE = re.compile(
    r"^(?:what(?:'s| is)?\s+(?:the\s+|today(?:'s)?\s+)?date(?:\s+today)?|"
    r"what\s+day\s+is\s+(?:it|today)|"
    r"today(?:'s)?\s+date|"
    r"current\s+date)$"
)

_MUTE_RE = re.compile(r"^(?:mute(?:\s+(?:the\s+)?(?:volume|sound|audio))?|volume\s+mute)$")
_UNMUTE_RE = re.compile(r"^(?:unmute(?:\s+(?:the\s+)?(?:volume|sound|audio))?|volume\s+unmute)$")
_VOL_UP_RE = re.compile(
    r"^(?:volume\s+up|turn\s+(?:the\s+)?volume\s+up|increase\s+(?:the\s+)?volume|louder)$"
)
_VOL_DOWN_RE = re.compile(
    r"^(?:volume\s+down|turn\s+(?:the\s+)?volume\s+down|decrease\s+(?:the\s+)?volume|quieter|softer)$"
)
_VOL_SET_RE = re.compile(
    r"^(?:set\s+(?:the\s+)?volume\s+(?:to\s+)?|volume\s+(?:to\s+)?)(\d{1,3})\s*%?$"
)

_LOCK_RE = re.compile(
    r"^(?:lock\s+(?:my\s+|the\s+)?(?:pc|computer|screen|workstation)|lock\s+screen)$"
)
_MEDIA_PLAY_PAUSE_RE = re.compile(
    r"^(?:pause(?:\s+(?:the\s+)?(?:music|song|track|spotify|audio))?|"
    r"(?:resume|unpause)(?:\s+(?:the\s+)?(?:music|song|track|spotify|audio))?|"
    r"play\s+(?:the\s+)?music)$"
)
_MEDIA_STOP_RE = re.compile(r"^stop\s+(?:the\s+)?(?:music|song|track|spotify|audio)$")
_MEDIA_NEXT_RE = re.compile(r"^(?:next|skip)\s+(?:the\s+)?(?:song|track)$")
_MEDIA_PREV_RE = re.compile(r"^(?:previous|prev)\s+(?:the\s+)?(?:song|track)$")
_SPOTIFY_PLAY_RE = re.compile(
    r"^(?:(?:open|launch|start)\s+spotify\s+and\s+play\s+(.+?)(?:\s+on\s+spotify)?|"
    r"play\s+(.+?)\s+on\s+spotify)$"
)
_OPEN_APP_RE = re.compile(r"^(?:open|launch|start)\s+([a-z0-9][a-z0-9 ._-]{0,40})$")


@dataclass(frozen=True)
class FastPathResult:
    """Result of a deterministic fast-path command execution."""

    tool: str
    args: dict[str, Any]
    reply: str


def normalize_command(text: str) -> str:
    """Normalize user text for strict anchored fast-path matching."""
    cleaned = (text or "").strip().lower()
    cleaned = _TRAILING_PUNCT_RE.sub("", cleaned).strip()
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned


def _execute_safe_tool(
    tools: Mapping[str, Callable[..., Any]],
    tool_name: str,
    args: dict[str, Any],
) -> FastPathResult | None:
    if classify_tool_tier(tool_name, args) != ActionTier.SAFE_AUTO:
        return None
    fn = tools.get(tool_name)
    if fn is None:
        return None
    try:
        inspect.signature(fn).bind(**args)
    except TypeError:
        return None
    result = str(fn(**args))
    return FastPathResult(tool=tool_name, args=args, reply=result)


def try_fastpath(
    user_text: str,
    tools: Mapping[str, Callable[..., Any]],
    *,
    allowed_apps: Iterable[str] | None = None,
    now: datetime | None = None,
) -> FastPathResult | None:
    """Match and execute an unambiguous, safe local command without calling an LLM.

    Returns ``None`` if ``user_text`` is ambiguous, conversational, or requires
    confirmation, so the caller can fall through to normal routing and LLM.
    """
    norm = normalize_command(user_text)
    if not norm:
        return None

    if _TIME_RE.match(norm):
        current = now or datetime.now()
        formatted = current.strftime("%I:%M %p").lstrip("0")
        return FastPathResult(tool="fastpath:time", args={}, reply=f"It's {formatted}.")

    if _DATE_RE.match(norm):
        current = now or datetime.now()
        formatted = current.strftime("%A, %B %d, %Y").replace(" 0", " ")
        return FastPathResult(tool="fastpath:date", args={}, reply=f"Today is {formatted}.")

    if _MUTE_RE.match(norm):
        return _execute_safe_tool(tools, "volume_control", {"action": "mute"})

    if _UNMUTE_RE.match(norm):
        return _execute_safe_tool(tools, "volume_control", {"action": "unmute"})

    if _VOL_UP_RE.match(norm):
        return _execute_safe_tool(tools, "volume_control", {"action": "up"})

    if _VOL_DOWN_RE.match(norm):
        return _execute_safe_tool(tools, "volume_control", {"action": "down"})

    vol_match = _VOL_SET_RE.match(norm)
    if vol_match:
        level = int(vol_match.group(1))
        if 0 <= level <= 100:
            return _execute_safe_tool(
                tools, "volume_control", {"action": "set", "level": level}
            )
        return None

    if _LOCK_RE.match(norm):
        return _execute_safe_tool(tools, "system_power", {"action": "lock"})

    if _MEDIA_PLAY_PAUSE_RE.match(norm):
        return _execute_safe_tool(tools, "media_control", {"action": "play_pause"})

    if _MEDIA_STOP_RE.match(norm):
        return _execute_safe_tool(tools, "media_control", {"action": "stop"})

    if _MEDIA_NEXT_RE.match(norm):
        return _execute_safe_tool(tools, "media_control", {"action": "next"})

    if _MEDIA_PREV_RE.match(norm):
        return _execute_safe_tool(tools, "media_control", {"action": "prev"})

    spotify_match = _SPOTIFY_PLAY_RE.match(norm)
    if spotify_match:
        query = (spotify_match.group(1) or spotify_match.group(2) or "").strip()
        if query:
            return _execute_safe_tool(tools, "play_spotify", {"query": query})

    app_match = _OPEN_APP_RE.match(norm)
    if app_match:
        app_name = app_match.group(1).strip()
        if not app_name or " and " in app_name or " or " in app_name:
            return None
        if allowed_apps is not None:
            allowset = {str(a).strip().lower() for a in allowed_apps if str(a).strip()}
            if app_name not in allowset:
                return None
        res = _execute_safe_tool(tools, "open_app", {"name": app_name})
        if res is not None and res.reply.startswith("Unknown app "):
            return None
        return res

    return None
