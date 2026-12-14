"""Tests for beyond.core.text."""

from __future__ import annotations

import pytest

from beyond.core.text import clean_for_speech, is_wake, pop_sentences, strip_wake_prefix, visible_text


def test_pop_sentences_streaming_and_final() -> None:
    sents, rest = pop_sentences("First sentence. Second! Third")
    assert sents == ["First sentence.", "Second!"]
    assert rest == "Third"

    sents_final, rest_final = pop_sentences(rest, final=True)
    assert sents_final == ["Third"]
    assert rest_final == ""


def test_pop_sentences_newlines_and_ellipsis() -> None:
    sents, rest = pop_sentences("Line one\nWait… Next? ")
    assert sents == ["Line one", "Wait…", "Next?"]
    assert rest == ""


def test_pop_sentences_empty_and_no_boundary() -> None:
    assert pop_sentences("") == ([], "")
    assert pop_sentences("", final=True) == ([], "")
    assert pop_sentences("Hello world.") == ([], "Hello world.")
    assert pop_sentences("Hello world.", final=True) == (["Hello world."], "")


@pytest.mark.parametrize(
    ("buf", "expected"),
    [
        ("Hello there", "Hello there"),
        ("<think>secret reasoning</think>Hello there", "Hello there"),
        ("<think>line1\nline2</think>Ok.<think>more</think> Done", "Ok. Done"),
        ("Hi <think>still thinking", "Hi "),
        ("prefix</think>after", "after"),
        ("Hello <", "Hello "),
        ("Hello <t", "Hello "),
        ("Hello <think", "Hello "),
        ("Hello </thin", "Hello "),
        ("2 < 3 and 4 > 1", "2 < 3 and 4 > 1"),
        ("  Leading space preserved", "  Leading space preserved"),
    ],
)
def test_visible_text_strips_think_and_partial_tags(buf: str, expected: str) -> None:
    assert visible_text(buf) == expected


def test_clean_for_speech_removes_urls_emojis_and_markdown() -> None:
    raw = "**Check** `this` out 🚀 at https://example.com/foo?bar=1 #cool | ok *now*"
    assert clean_for_speech(raw) == "Check this out at cool ok now"


def test_clean_for_speech_url_only_returns_empty() -> None:
    assert clean_for_speech("https://example.org/path") == ""


@pytest.mark.parametrize(
    ("heard", "wake_word", "expected"),
    [
        ("beyond", "beyond", True),
        ("Hey Beyond, what time is it?", "beyond", True),
        ("be yond open chrome", "beyond", True),
        ("beond", "beyond", True),
        ("beyon", "beyond", True),
        ("hello computer", "beyond", False),
        ("hey jarvis", "jarvis", True),
        ("hey beyond", "jarvis", False),
        ("", "beyond", False),
        ("beyond", "", False),
    ],
)
def test_is_wake(heard: str, wake_word: str, expected: bool) -> None:
    assert is_wake(heard, wake_word=wake_word) is expected


@pytest.mark.parametrize(
    ("text", "wake_word", "expected"),
    [
        ("beyond", "beyond", ""),
        ("Beyond.", "beyond", ""),
        ("hey beyond,", "beyond", ""),
        ("ok beyond:", "beyond", ""),
        ("Hey Beyond, open notepad", "beyond", "open notepad"),
        ("OKAY, BEYOND: set a timer for 5 minutes", "beyond", "set a timer for 5 minutes"),
        ("beyond open chrome", "beyond", "open chrome"),
        ("  Hi Beyond! what time is it?  ", "beyond", "what time is it?"),
        ("beyonders assemble", "beyond", "beyonders assemble"),
        ("tell me about beyond", "beyond", "tell me about beyond"),
        ("hey jarvis, status report", "jarvis", "status report"),
        ("  ", "beyond", ""),
        ("beyond, hello", "", "beyond, hello"),
    ],
)
def test_strip_wake_prefix(text: str, wake_word: str, expected: str) -> None:
    assert strip_wake_prefix(text, wake_word=wake_word) == expected
