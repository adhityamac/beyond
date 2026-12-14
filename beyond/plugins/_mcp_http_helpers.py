"""URL validation, SSRF protection, and SSE parsing helpers for HTTP/SSE MCP."""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

from beyond.plugins._mcp_common import MCPError
from beyond.tools.web_reader import validate_public_url

_ALLOWED_SCHEMES = frozenset({"http", "https"})


def _is_loopback_host(hostname: str) -> bool:
    """Return True if ``hostname`` is ``localhost`` or a loopback IP literal."""
    host = hostname.rstrip(".").lower()
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    return ip.is_loopback


def _domain_matches(hostname: str, pattern: str) -> bool:
    """Match ``hostname`` against an exact or ``*.domain`` allowlist entry."""
    if pattern.startswith("*."):
        base = pattern[2:]
        return bool(base) and hostname.endswith(f".{base}") and hostname != base
    return hostname == pattern


def validate_mcp_url(
    url: str,
    allowed_domains: Sequence[str] | Iterable[str] = (),
    resolver: Callable[..., list[Any]] | None = None,
) -> str:
    """Validate an HTTP/SSE MCP server URL with localhost-by-default & SSRF checks.

    Localhost targets (``localhost``, ``127.0.0.1``, ``[::1]``) are allowed over
    ``http://`` or ``https://`` without an allowlist. Any non-localhost target
    must use ``https://``, match ``allowed_domains``, and pass
    :func:`beyond.tools.web_reader.validate_public_url`.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("MCP server URL must not be empty.")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"Unsupported MCP URL scheme {parsed.scheme!r}. Only http and https are allowed."
        )

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("MCP server URL must not contain embedded credentials.")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("MCP server URL must include a valid hostname.")

    _ = parsed.port

    if _is_loopback_host(hostname):
        return cleaned

    if scheme != "https":
        raise ValueError(
            f"Remote MCP server URL {cleaned!r} must use https:// (got {scheme!r})."
        )

    normalized_allowlist = [
        d.strip().rstrip(".").lower()
        for d in allowed_domains
        if isinstance(d, str) and d.strip()
    ]
    if not normalized_allowlist:
        raise ValueError(
            f"Remote MCP server {hostname!r} rejected: explicit allowed_domains required."
        )

    host_lower = hostname.rstrip(".").lower()
    if not any(_domain_matches(host_lower, entry) for entry in normalized_allowlist):
        raise ValueError(
            f"Remote MCP server {hostname!r} is not in allowed_domains."
        )

    return validate_public_url(cleaned, resolver=resolver)


def extract_rpc_result(msg: Mapping[str, Any], server_name: str) -> Any:
    """Extract ``result`` from a JSON-RPC 2.0 response or raise :class:`MCPError`."""
    if msg.get("error") is not None:
        err = msg["error"]
        err_msg = err.get("message") or json.dumps(err) if isinstance(err, Mapping) else str(err)
        raise MCPError(f"MCP server {server_name!r} error: {err_msg}")
    return msg.get("result", {})


def match_json_payload(payload: Any, expected_id: int, server_name: str) -> tuple[bool, Any]:
    """Return ``(matched, result)`` if ``payload`` contains ``expected_id``."""
    items = payload if isinstance(payload, list) else [payload]
    for item in items:
        if isinstance(item, Mapping) and item.get("id") == expected_id:
            return True, extract_rpc_result(item, server_name)
    return False, None


def parse_sse_response(
    lines: Iterable[str],
    expected_id: int,
    server_name: str,
) -> Any:
    """Parse an SSE ``text/event-stream`` response for ``expected_id``."""
    data_lines: list[str] = []

    def _flush_event() -> tuple[bool, Any]:
        if not data_lines:
            return False, None
        raw = "\n".join(data_lines)
        data_lines.clear()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return False, None
        return match_json_payload(parsed, expected_id, server_name)

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            matched, result = _flush_event()
            if matched:
                return result
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))

    matched, result = _flush_event()
    if matched:
        return result
    raise MCPError(
        f"MCP server {server_name!r} SSE stream ended without response for id={expected_id}"
    )
