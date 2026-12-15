"""System prompt construction and token-budget enforcement for the agent loop."""

from __future__ import annotations

from collections.abc import Sequence

MAX_SYSTEM_PROMPT_TOKENS = 1500

_CHARS_PER_TOKEN = 4

_CORE_RULES = (
    "Speak naturally, warmly, and concisely in one or two short sentences suitable "
    "for text-to-speech. Avoid markdown, bullet lists, emojis, and reading out "
    "raw URLs or file paths.\n"
    "Use tools only when needed with zero pre-tool chatter—do not narrate or "
    "announce that you are about to call a tool. When calling a tool, call it "
    "immediately with NO introductory text. Only speak a brief 1-2 sentence "
    "confirmation after the tool result arrives.\n"
    "Never fabricate, guess, or imply tool results or actions you did not execute. "
    "To perform ANY action on the PC (opening apps, checking windows, files, "
    "timers, volume, web search), you MUST invoke a tool call first—NEVER claim "
    "you opened, checked, or confirmed something unless a tool ran in this turn "
    "and returned that result. If you lack a tool for an action or do not know "
    "a local system fact, say so plainly—never pretend an action is ready or guess.\n"
    "If speech recognition looks garbled or names an unknown model or app, ask "
    "briefly for clarification instead of agreeing.\n"
    "For multi-step tasks, execute safe steps in sequence; if any tool returns "
    "CONFIRM_REQUIRED, stop and ask the user for explicit confirmation before "
    "retrying with confirm=True."
)


def estimate_tokens(text: str) -> int:
    """Estimate token count using a deterministic ~4 chars/token heuristic."""
    if not text:
        return 0
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def _truncate_chars(text: str, max_chars: int) -> str:
    """Truncate text to at most max_chars characters."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def _format_list_section(title: str, items: Sequence[str], max_chars: int) -> str:
    """Format a titled bullet section fitting within max_chars."""
    cleaned = [item.strip() for item in items if item and item.strip()]
    if not cleaned or max_chars <= 0:
        return ""

    header = f"\n\n{title}:"
    if len(header) + 6 > max_chars:
        return ""

    lines = [header]
    used = len(header)
    for item in cleaned:
        entry = f"\n- {item}"
        if used + len(entry) <= max_chars:
            lines.append(entry)
            used += len(entry)
            continue
        if len(lines) == 1:
            avail = max_chars - used - 3  # reserve for "\n- "
            if avail > 0:
                lines.append(f"\n- {_truncate_chars(item, avail)}")
        break
    return "".join(lines)


def _format_text_section(title: str, text: str, max_chars: int) -> str:
    """Format a titled free-text section fitting within max_chars."""
    cleaned = text.strip()
    if not cleaned or max_chars <= 0:
        return ""

    header = f"\n\n{title}:\n"
    if len(header) + 4 > max_chars:
        return ""
    return header + _truncate_chars(cleaned, max_chars - len(header))


def build_system_prompt(
    name: str = "Beyond",
    memories: Sequence[str] = (),
    knowledge_snippets: Sequence[str] = (),
    extra_instructions: str = "",
    max_tokens: int = MAX_SYSTEM_PROMPT_TOKENS,
) -> str:
    """Build the agent system prompt while strictly enforcing max_tokens."""
    if max_tokens <= 0:
        return ""

    max_chars = max_tokens * _CHARS_PER_TOKEN
    assistant_name = name.strip() or "Beyond"
    base = (
        f"You are {assistant_name}, a personal voice assistant on the user's "
        f"Windows PC.\n{_CORE_RULES}"
    )

    if len(base) >= max_chars:
        return _truncate_chars(base, max_chars)

    sections: list[tuple[str, str | Sequence[str], bool]] = []
    if extra_instructions and extra_instructions.strip():
        sections.append(("Extra instructions", extra_instructions, False))
    if any(m and m.strip() for m in memories):
        sections.append(("Relevant memories", memories, True))
    if any(k and k.strip() for k in knowledge_snippets):
        sections.append(("Relevant knowledge", knowledge_snippets, True))

    remaining = max_chars - len(base)
    parts = [base]
    for idx, (title, content, is_list) in enumerate(sections):
        slots_left = len(sections) - idx
        budget = remaining // slots_left
        if is_list:
            rendered = _format_list_section(title, content, budget)  # type: ignore[arg-type]
        else:
            rendered = _format_text_section(title, content, budget)  # type: ignore[arg-type]
        if rendered:
            parts.append(rendered)
            remaining -= len(rendered)

    prompt = "".join(parts)
    if estimate_tokens(prompt) > max_tokens:
        prompt = _truncate_chars(prompt, max_chars)
    return prompt
