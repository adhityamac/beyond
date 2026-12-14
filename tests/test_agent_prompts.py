"""Unit tests for beyond.agent.prompts."""

from __future__ import annotations

import pytest

from beyond.agent.prompts import (
    MAX_SYSTEM_PROMPT_TOKENS,
    build_system_prompt,
    estimate_tokens,
)


def test_max_system_prompt_tokens_constant() -> None:
    assert MAX_SYSTEM_PROMPT_TOKENS == 1500


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        ("a", 1),
        ("abcd", 1),
        ("abcde", 2),
        ("x" * 400, 100),
    ],
)
def test_estimate_tokens_deterministic(text: str, expected: int) -> None:
    assert estimate_tokens(text) == expected
    assert estimate_tokens(text) == estimate_tokens(text)


def test_build_system_prompt_empty_inputs_and_core_rules() -> None:
    prompt = build_system_prompt()
    lower = prompt.lower()

    assert "Beyond" in prompt
    assert "concise" in lower or "short" in lower
    assert "zero pre-tool chatter" in lower
    assert "do not narrate" in lower
    assert "never fabricate" in lower
    assert "confirmation" in lower
    assert "Relevant memories:" not in prompt
    assert "Relevant knowledge:" not in prompt
    assert "Extra instructions:" not in prompt
    assert estimate_tokens(prompt) <= MAX_SYSTEM_PROMPT_TOKENS


def test_build_system_prompt_includes_optional_sections() -> None:
    prompt = build_system_prompt(
        name="Jarvis",
        memories=["User lives in Seattle", "   ", "Prefers dark mode"],
        knowledge_snippets=["Project uses Python 3.12", ""],
        extra_instructions="Focus on calendar tasks.",
    )

    assert "Jarvis" in prompt
    assert "User lives in Seattle" in prompt
    assert "Prefers dark mode" in prompt
    assert "Project uses Python 3.12" in prompt
    assert "Focus on calendar tasks." in prompt
    assert estimate_tokens(prompt) <= MAX_SYSTEM_PROMPT_TOKENS


def test_build_system_prompt_enforces_budget_on_huge_inputs() -> None:
    huge_memories = [f"Memory item {i}: " + ("m" * 300) for i in range(100)]
    huge_knowledge = [f"Knowledge snippet {i}: " + ("k" * 300) for i in range(100)]
    huge_extra = "Extra rule: " + ("e" * 20000)

    prompt = build_system_prompt(
        memories=huge_memories,
        knowledge_snippets=huge_knowledge,
        extra_instructions=huge_extra,
    )

    assert estimate_tokens(prompt) <= MAX_SYSTEM_PROMPT_TOKENS
    assert "Extra instructions:" in prompt
    assert "Relevant memories:" in prompt
    assert "Relevant knowledge:" in prompt


@pytest.mark.parametrize("max_tokens", [0, 1, 25, 100, 300, 1500])
def test_build_system_prompt_never_exceeds_custom_max_tokens(max_tokens: int) -> None:
    prompt = build_system_prompt(
        memories=["fact " * 200] * 10,
        knowledge_snippets=["doc " * 200] * 10,
        extra_instructions="be extra careful " * 200,
        max_tokens=max_tokens,
    )

    assert estimate_tokens(prompt) <= max_tokens
