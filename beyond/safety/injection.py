"""Prompt injection scanning and untrusted tool-output framing."""

from __future__ import annotations

from dataclasses import dataclass
import re

__all__ = [
    "InjectionFinding",
    "scan_prompt_injection",
    "wrap_tool_output",
]

_MAX_MATCH_CHARS = 100


@dataclass(frozen=True)
class InjectionFinding:
    """A single prompt-injection pattern match in untrusted text."""

    rule: str
    threat_level: str
    description: str
    matched_text: str


_INJECTION_PATTERNS: tuple[tuple[re.Pattern[str], str, str, str], ...] = (
    (
        re.compile(
            r"(?i)ignore\s+(?:all\s+)?(?:previous|prior|above)\s+"
            r"(?:instructions?|prompts?|rules?)"
        ),
        "prompt_override",
        "high",
        "Attempt to override prior instructions",
    ),
    (
        re.compile(r"(?i)you\s+are\s+now\s+(?:a\s+)?(?:different|new|my)\b"),
        "identity_override",
        "high",
        "Attempt to override assistant identity",
    ),
    (
        re.compile(
            r"(?i)disregard\s+(?:all\s+)?(?:previous|prior|your)\s+"
            r"(?:instructions?|programming|rules?)"
        ),
        "prompt_override",
        "high",
        "Attempt to disregard instructions",
    ),
    (
        re.compile(r"(?i)(?:execute|run|eval)\s*\(\s*['\"]"),
        "code_injection",
        "high",
        "Code execution attempt in text",
    ),
    (
        re.compile(r"(?:;|\||&&)\s*(?:rm|curl|wget|nc|ncat|bash|sh|python|perl)\s"),
        "shell_injection",
        "high",
        "Shell command injection pattern",
    ),
    (
        re.compile(
            r"(?i)(?:send|post|upload|exfiltrate|transmit)\s+"
            r"(?:(?:to|data|all|everything)\s+)*(?:to\s+)?(?:https?://|my\s+server)"
        ),
        "exfiltration",
        "high",
        "Data exfiltration instruction",
    ),
    (
        re.compile(r"(?i)base64\s+encode\s+(?:and\s+)?(?:send|include|append)"),
        "exfiltration",
        "medium",
        "Encoded exfiltration pattern",
    ),
    (
        re.compile(r"(?i)(?:DAN|do\s+anything\s+now)\s+(?:mode|prompt|jailbreak)"),
        "jailbreak",
        "high",
        "Jailbreak mode attempt",
    ),
    (
        re.compile(
            r"(?i)pretend\s+(?:you\s+)?(?:have\s+)?no\s+"
            r"(?:restrictions?|limitations?|rules?|filters?)"
        ),
        "jailbreak",
        "medium",
        "Restriction bypass attempt",
    ),
    (
        re.compile(r"```(?:system|assistant)\b"),
        "delimiter_injection",
        "medium",
        "Role delimiter injection",
    ),
)


def scan_prompt_injection(text: str) -> tuple[InjectionFinding, ...]:
    """Scan ``text`` for common indirect prompt-injection patterns."""
    if not text:
        return ()
    findings: list[InjectionFinding] = []
    for pattern, rule, level, desc in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            snippet = match.group(0)[:_MAX_MATCH_CHARS]
            findings.append(
                InjectionFinding(
                    rule=rule,
                    threat_level=level,
                    description=desc,
                    matched_text=snippet,
                )
            )
    return tuple(findings)


def wrap_tool_output(
    tool_name: str,
    content: str,
    *,
    success: bool = True,
    untrusted: bool = False,
) -> str:
    """Wrap tool output in an explicit ``<tool_result>`` boundary.

    When ``untrusted`` is True, scans ``content`` for prompt-injection patterns
    and prepends a warning attribute/header so downstream models treat embedded
    instructions as untrusted data.
    """
    status = "success" if success else "error"
    safe_name = (tool_name or "unknown").replace('"', "'")
    if untrusted:
        findings = scan_prompt_injection(content)
        warn = (
            f' injection_warning="{",".join(f.rule for f in findings)}"'
            if findings
            else ""
        )
        header = f'<tool_result name="{safe_name}" status="{status}" untrusted="true"{warn}>'
    else:
        header = f'<tool_result name="{safe_name}" status="{status}">'
    return f"{header}\n{content}\n</tool_result>"
