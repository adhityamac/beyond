"""Stdio and Streamable HTTP/SSE MCP client and tool loader for Beyond."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

from beyond.plugins._mcp_common import (
    MCP_PROTOCOL_VERSION,
    MCPClient,
    MCPError,
    _make_tool_wrapper,
    _sanitize_tool_name,
)
from beyond.plugins._mcp_http import MCPHttpClient
from beyond.plugins._mcp_http_helpers import validate_mcp_url
from beyond.plugins._mcp_stdio import MCPStdioClient

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "MCPClient",
    "MCPError",
    "MCPHttpClient",
    "MCPStdioClient",
    "load_mcp_tools",
    "validate_mcp_url",
]

logger = logging.getLogger(__name__)
_HTTP_TRANSPORTS = frozenset({"http", "https", "sse", "streamable_http", "streamable-http"})


def _build_client(
    server_name: str,
    raw_cfg: Mapping[str, Any],
    stdio_factory: Callable[..., MCPClient],
    http_factory: Callable[..., MCPClient],
) -> MCPClient | None:
    """Instantiate a stdio or HTTP/SSE MCP client from a config entry."""
    transport = str(raw_cfg.get("transport") or "").strip().lower()
    url = str(raw_cfg.get("url") or "").strip()
    timeout = float(raw_cfg.get("timeout", 15.0))

    if transport in _HTTP_TRANSPORTS or (not transport and url):
        if not url:
            logger.warning("Skipping MCP server %r: missing url", server_name)
            return None
        raw_domains = raw_cfg.get("allowed_domains") or ()
        allowed_domains = (
            (raw_domains,) if isinstance(raw_domains, str) else tuple(str(d) for d in raw_domains)
        )
        raw_headers = raw_cfg.get("headers")
        headers = (
            {str(k): str(v) for k, v in raw_headers.items()}
            if isinstance(raw_headers, Mapping)
            else None
        )
        return http_factory(
            name=server_name,
            url=url,
            allowed_domains=allowed_domains,
            headers=headers,
            timeout=timeout,
        )

    command = str(raw_cfg.get("command") or "").strip()
    if not command:
        logger.warning("Skipping MCP server %r: missing command", server_name)
        return None
    args = tuple(str(a) for a in (raw_cfg.get("args") or ()))
    raw_env = raw_cfg.get("env")
    env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, Mapping) else None
    return stdio_factory(name=server_name, command=command, args=args, env=env, timeout=timeout)


def load_mcp_tools(
    servers_config: Mapping[str, Mapping[str, Any]],
    client_factory: Callable[..., MCPClient] | None = None,
    http_client_factory: Callable[..., MCPClient] | None = None,
) -> tuple[list[MCPClient], dict[str, Callable[..., str]]]:
    """Connect enabled MCP servers (stdio or HTTP/SSE) and wrap tools as Beyond ``@tool``s."""
    stdio_factory = client_factory or MCPStdioClient
    http_factory = http_client_factory or MCPHttpClient
    clients: list[MCPClient] = []
    tools: dict[str, Callable[..., str]] = {}

    for server_name, raw_cfg in servers_config.items():
        if not isinstance(raw_cfg, Mapping) or not bool(raw_cfg.get("enabled", True)):
            continue

        client: MCPClient | None = None
        try:
            client = _build_client(server_name, raw_cfg, stdio_factory, http_factory)
            if client is None:
                continue
            client.start()
            client.initialize()
            tool_defs = client.list_tools()
        except Exception as exc:
            logger.warning("Failed to load MCP server %r: %s", server_name, exc)
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            continue

        timeout = float(raw_cfg.get("timeout", 15.0))
        tier = int(raw_cfg.get("tier", 1))
        clients.append(client)
        for tool_def in tool_defs:
            remote_name = str(tool_def.get("name") or "").strip()
            if not remote_name:
                continue
            fn_name = _sanitize_tool_name(server_name, remote_name)
            if fn_name in tools:
                suffix = 2
                while f"{fn_name}_{suffix}" in tools:
                    suffix += 1
                fn_name = f"{fn_name}_{suffix}"
            description = str(tool_def.get("description") or "").strip()
            tools[fn_name] = _make_tool_wrapper(
                client=client,
                tool_name=remote_name,
                fn_name=fn_name,
                description=description,
                tier=tier,
                timeout=timeout,
            )

    return clients, tools
