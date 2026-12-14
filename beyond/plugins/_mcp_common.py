"""Shared constants, helpers, and tool wrapper for Beyond MCP clients."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from beyond.core.policy import TaintSource
from beyond.tools.meta import tool

MCP_PROTOCOL_VERSION = "2024-11-05"
_NON_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]")


class MCPError(RuntimeError):
    """Raised when an MCP server fails to start, communicate, or execute a tool."""


class MCPClient(Protocol):
    """Common interface implemented by stdio and HTTP/SSE MCP clients."""

    name: str
    server_info: dict[str, Any]
    capabilities: dict[str, Any]

    def start(self) -> None: ...
    def initialize(self) -> dict[str, Any]: ...
    def list_tools(self) -> list[dict[str, Any]]: ...
    def call_tool(self, tool_name: str, arguments: Mapping[str, Any] | None = None) -> str: ...
    def close(self) -> None: ...


def _sanitize_tool_name(server_name: str, tool_name: str) -> str:
    """Build a valid Python identifier for an MCP tool."""
    raw = f"mcp_{server_name}_{tool_name}"
    return _NON_IDENT_RE.sub("_", raw)


def _extract_tool_text(result: Any, tool_name: str) -> str:
    """Extract a plain-text string from an MCP ``tools/call`` result."""
    if isinstance(result, str):
        return result
    if isinstance(result, Mapping):
        content = result.get("content")
        is_error = bool(result.get("isError", False))
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, Mapping):
                    if "text" in item:
                        parts.append(str(item["text"]))
                    elif (
                        item.get("type") == "resource"
                        and isinstance(item.get("resource"), Mapping)
                        and "text" in item["resource"]
                    ):
                        parts.append(str(item["resource"]["text"]))
                    else:
                        parts.append(json.dumps(item))
                else:
                    parts.append(str(item))
            text = "\n".join(parts)
        elif content is not None:
            text = str(content)
        else:
            text = json.dumps(result)

        if is_error:
            raise MCPError(text or f"MCP tool {tool_name!r} returned an error")
        return text
    return str(result)


def _make_tool_wrapper(
    client: MCPClient,
    tool_name: str,
    fn_name: str,
    description: str,
    *,
    tier: int = 1,
    timeout: float = 15.0,
) -> Callable[..., str]:
    """Wrap an MCP tool as a policy-tagged Beyond ``@tool`` with ``TaintSource.MCP``."""

    @tool(tier=tier, group="mcp", timeout=timeout, name=fn_name)
    def _mcp_tool(**kwargs: Any) -> str:
        return client.call_tool(tool_name, kwargs)

    _mcp_tool.__name__ = fn_name
    _mcp_tool.__qualname__ = fn_name
    _mcp_tool.__doc__ = description or f"MCP tool {tool_name}"
    _mcp_tool.taint_source = TaintSource.MCP  # type: ignore[attr-defined]
    return _mcp_tool
