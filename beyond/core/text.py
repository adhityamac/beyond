"""Pure text streaming, filtering, speech cleaning, and wake-word helpers."""

from __future__ import annotations

import difflib
import re

__all__ = [
    "pop_sentences",
    "visible_text",
    "clean_for_speech",
    "is_wake",
    "strip_wake_prefix",
]

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
_MARKDOWN_SYMBOLS = re.compile(r"[*_`#>~|]")
_URLS = re.compile(r"https?://\S+")
_WHITESPACE = re.compile(r"\s+")
_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.S)
_PARTIAL_TAG = re.compile(r"<[^>]{0,7}$")
_WORD_TOKENS = re.compile(r"[a-z0-9]+")


def pop_sentences(text: str, final: bool = False) -> tuple[list[str], str]:
    """Split off finished sentences; return (sentences, unfinished remainder)."""
    parts = _SENT_SPLIT.split(text)
    if final:
        return [p.strip() for p in parts if p.strip()], ""
    return [p.strip() for p in parts[:-1] if p.strip()], parts[-1]


def visible_text(buf: str) -> str:
    """Hide <think>...</think> blocks (and half-arrived tags) from spoken output."""
    text = _THINK_BLOCK.sub("", buf)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    idx = text.find("<think>")
    if idx != -1:
        text = text[:idx]
    match = _PARTIAL_TAG.search(text)
    return text[: match.start()] if match else text


def clean_for_speech(s: str) -> str:
    """Remove URLs, emoji, and markdown symbols before TTS synthesis."""
    cleaned = _URLS.sub("", s)
    cleaned = _EMOJI.sub("", cleaned)
    cleaned = _MARKDOWN_SYMBOLS.sub("", cleaned)
    cleaned = re.sub(r"-{2,}", " ", cleaned)
    cleaned = _WHITESPACE.sub(" ", cleaned).strip()
    return cleaned if any(ch.isalnum() for ch in cleaned) else ""


def is_wake(text: str, wake_word: str = "beyond") -> bool:
    """Return True when transcribed text contains an approximate match to wake_word."""
    target = "".join(_WORD_TOKENS.findall(wake_word.lower()))
    if not target:
        return False
    words = _WORD_TOKENS.findall(text.lower())
    candidates = words + [a + b for a, b in zip(words, words[1:])]
    return any(
        difflib.SequenceMatcher(None, cand, target).ratio() >= 0.85
        for cand in candidates
    )


def strip_wake_prefix(text: str, wake_word: str = "beyond") -> str:
    """Strip a leading wake phrase (e.g. 'Hey Beyond,') and return the command."""
    stripped = text.strip()
    if not stripped:
        return ""
    wake = wake_word.strip()
    if not wake:
        return stripped
    wake_pat = r"\s+".join(re.escape(part) for part in wake.split())
    pattern = rf"^(?:(?:hey|hi|hello|ok|okay|yo)[\s,]+)?{wake_pat}\b[\s,:;.!?\-—]*"
    return re.sub(pattern, "", stripped, count=1, flags=re.IGNORECASE).strip()
