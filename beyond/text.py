"""Backward-compatible re-export of pure text helpers from beyond.core.text."""

from __future__ import annotations

from beyond.core.text import (
    clean_for_speech,
    is_wake,
    pop_sentences,
    strip_wake_prefix,
    visible_text,
)

__all__ = [
    "pop_sentences",
    "visible_text",
    "clean_for_speech",
    "is_wake",
    "strip_wake_prefix",
]
