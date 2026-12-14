"""Streaming sentence boundary splitter for incremental TTS synthesis."""

from __future__ import annotations

import re

__all__ = ["SentenceSplitter", "split_sentences"]

_BOUNDARY_RE = re.compile(r"([.!?…]+[\"'\)\]]*)(\s+)|(\n+)")
_MULTI_DOT_ABBREV_RE = re.compile(r"^(?:[A-Za-z]{1,3}\.){2,}$")
_SINGLE_INITIAL_RE = re.compile(r"^[A-Za-z]\.$")
_NUMBERED_LIST_RE = re.compile(r"^\d+\.$")

_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "st.",
        "rev.",
        "gen.",
        "col.",
        "lt.",
        "sgt.",
        "capt.",
        "hon.",
        "pres.",
        "vs.",
        "etc.",
        "eg.",
        "ie.",
        "al.",
        "fig.",
        "no.",
        "vol.",
        "pp.",
        "approx.",
        "est.",
        "inc.",
        "ltd.",
        "corp.",
        "co.",
        "jan.",
        "feb.",
        "mar.",
        "apr.",
        "aug.",
        "sept.",
        "sep.",
        "oct.",
        "nov.",
        "dec.",
    }
)


def _is_ellipsis(punct: str) -> bool:
    stripped = punct.rstrip("\"' )]")
    return stripped.endswith("...") or stripped.endswith("…")


def _last_word_token(segment: str) -> str:
    token = segment.rsplit(None, 1)[-1] if segment else ""
    return token.strip("\"'()[]")


def _is_abbreviation(token: str) -> bool:
    if not token:
        return False
    if _SINGLE_INITIAL_RE.match(token) or _MULTI_DOT_ABBREV_RE.match(token):
        return True
    return token.lower() in _ABBREVIATIONS


class SentenceSplitter:
    """Incrementally split streamed text chunks into speakable sentences.

    Buffers incomplete text across chunk boundaries and avoids false splits on
    abbreviations, decimals, ellipses before lowercase continuations, and
    numbered list prefixes or very short fragments.
    """

    def __init__(self, min_chars: int = 4) -> None:
        self.min_chars = max(0, min_chars)
        self._buf = ""

    @property
    def buffer(self) -> str:
        """Return currently buffered unfinished text."""
        return self._buf

    def feed(self, chunk: str) -> list[str]:
        """Append ``chunk`` and return any newly completed sentences."""
        if not chunk:
            return []
        self._buf += chunk
        emitted: list[str] = []
        start = 0

        for match in _BOUNDARY_RE.finditer(self._buf):
            if match.group(3) is not None:
                candidate = self._buf[start : match.start(3)].strip()
                if candidate and len(candidate) >= self.min_chars:
                    emitted.append(candidate)
                    start = match.end(3)
                continue

            punct = match.group(1)
            candidate = self._buf[start : match.end(1)].strip()
            if not candidate or len(candidate) < self.min_chars:
                continue
            if _NUMBERED_LIST_RE.match(candidate):
                continue

            if _is_ellipsis(punct):
                after = self._buf[match.end() :]
                if after and after[0].islower():
                    continue
            elif punct.rstrip("\"' )]").endswith("."):
                token = _last_word_token(self._buf[start : match.end(1)])
                if _is_abbreviation(token):
                    continue

            emitted.append(candidate)
            start = match.end()

        self._buf = self._buf[start:]
        return emitted

    def flush(self) -> str | None:
        """Flush and return any remaining buffered text, or None if empty."""
        rem = self._buf.strip()
        self._buf = ""
        return rem or None

    def reset(self) -> None:
        """Clear any buffered text."""
        self._buf = ""


def split_sentences(
    text: str,
    *,
    final: bool = True,
    min_chars: int = 4,
) -> tuple[list[str], str]:
    """Split ``text`` into ``(completed_sentences, remainder)``."""
    splitter = SentenceSplitter(min_chars=min_chars)
    sentences = splitter.feed(text)
    if final:
        tail = splitter.flush()
        if tail:
            sentences.append(tail)
        return sentences, ""
    return sentences, splitter.buffer


def stream_sentences(
    chunks,
    *,
    min_chars: int,
    is_aborted,
    on_sentence,
) -> None:
    """Feed text chunks into ``SentenceSplitter`` and emit sentences until aborted."""
    splitter = SentenceSplitter(min_chars=min_chars)
    for chunk in chunks:
        if is_aborted():
            return
        for sentence in splitter.feed(chunk):
            if not on_sentence(sentence):
                return
    if is_aborted():
        return
    tail = splitter.flush()
    if tail:
        on_sentence(tail)
