"""Streamable HTTP/SSE MCP (Model Context Protocol) client."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from beyond.plugins._mcp_common import (
    MCP_PROTOCOL_VERSION,
    MCPError,
    _extract_tool_text,
)
from beyond.plugins._mcp_http_helpers import (
    match_json_payload,
    parse_sse_response,
    validate_mcp_url,
)


class MCPHttpClient:
    """Thread-safe JSON-RPC 2.0 client for a Streamable HTTP/SSE MCP server."""

    def __init__(
        self,
        name: str,
        url: str,
        allowed_domains: Sequence[str] = (),
        headers: Mapping[str, str] | None = None,
        timeout: float = 15.0,
        resolver: Callable[..., list[Any]] | None = None,
        transport: httpx.BaseTransport | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.allowed_domains = tuple(allowed_domains)
        self.headers = dict(headers) if headers is not None else {}
        self.timeout = float(timeout)
        self._resolver = resolver
        self._transport = transport
        self._external_client = http_client is not None
        self._client: httpx.Client | None = http_client
        self.url = validate_mcp_url(
            url, allowed_domains=self.allowed_domains, resolver=self._resolver
        )
        self._lock = threading.RLock()
        self._next_id = 0
        self._session_id: str | None = None
        self._initialized = False
        self.server_info: dict[str, Any] = {}
        self.capabilities: dict[str, Any] = {}

    def __enter__(self) -> MCPHttpClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        """Validate the endpoint URL and initialize the HTTP client."""
        with self._lock:
            self.url = validate_mcp_url(
                self.url, allowed_domains=self.allowed_domains, resolver=self._resolver
            )
            if self._client is None:
                self._client = httpx.Client(
                    timeout=self.timeout,
                    follow_redirects=False,
                    transport=self._transport,
                )

    def initialize(self) -> dict[str, Any]:
        """Perform the MCP ``initialize`` handshake and send ``notifications/initialized``."""
        with self._lock:
            if self._client is None:
                self.start()

            result = self._request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "beyond", "version": "0.1.0"},
                },
            )
            if isinstance(result, Mapping):
                self.capabilities = dict(result.get("capabilities") or {})
                self.server_info = dict(result.get("serverInfo") or {})
            else:
                self.capabilities = {}
                self.server_info = {}

            self._notify("notifications/initialized")
            self._initialized = True
            return dict(result) if isinstance(result, Mapping) else {}

    def list_tools(self) -> list[dict[str, Any]]:
        """Discover available tools from the MCP server."""
        with self._lock:
            if not self._initialized:
                self.initialize()

            tools: list[dict[str, Any]] = []
            cursor: str | None = None
            while True:
                params: dict[str, Any] = {"cursor": cursor} if cursor is not None else {}
                result = self._request("tools/list", params)
                if not isinstance(result, Mapping):
                    break
                batch = result.get("tools", [])
                if isinstance(batch, list):
                    tools.extend(dict(item) for item in batch if isinstance(item, Mapping))
                next_cursor = result.get("nextCursor")
                if not next_cursor:
                    break
                cursor = str(next_cursor)
            return tools

    def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> str:
        """Invoke a tool on the MCP server and return its text output."""
        with self._lock:
            if not self._initialized:
                self.initialize()

            result = self._request(
                "tools/call",
                {
                    "name": tool_name,
                    "arguments": dict(arguments) if arguments is not None else {},
                },
            )
            return _extract_tool_text(result, tool_name)

    def close(self) -> None:
        """Close the HTTP client and terminate any active MCP session."""
        with self._lock:
            client = self._client
            session_id = self._session_id
            self._session_id = None
            self._initialized = False
            if client is not None:
                if session_id:
                    try:
                        client.delete(
                            self.url,
                            headers={**self.headers, "Mcp-Session-Id": session_id},
                        )
                    except Exception:
                        pass
                if not self._external_client:
                    try:
                        client.close()
                    except Exception:
                        pass
                self._client = None

    def _next_request_id(self) -> int:
        with self._lock:
            self._next_id += 1
            return self._next_id

    def _build_headers(self) -> dict[str, str]:
        hdrs = {
            **self.headers,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            hdrs["Mcp-Session-Id"] = self._session_id
        return hdrs

    def _post_jsonrpc(self, payload: Mapping[str, Any]) -> httpx.Response:
        client = self._client
        if client is None:
            raise MCPError(f"MCP HTTP server {self.name!r} is not started")
        try:
            resp = client.post(
                self.url,
                json=dict(payload),
                headers=self._build_headers(),
            )
        except httpx.HTTPError as exc:
            raise MCPError(f"MCP server {self.name!r} HTTP request failed: {exc}") from exc

        if resp.status_code >= 400:
            raise MCPError(
                f"MCP server {self.name!r} returned HTTP {resp.status_code}"
            )
        session_id = resp.headers.get("mcp-session-id")
        if session_id:
            self._session_id = session_id
        return resp

    def _request(self, method: str, params: Mapping[str, Any] | None = None) -> Any:
        req_id = self._next_request_id()
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = dict(params)

        resp = self._post_jsonrpc(payload)
        content_type = (resp.headers.get("content-type") or "").lower()
        if "text/event-stream" in content_type:
            return parse_sse_response(resp.text.splitlines(), req_id, self.name)

        try:
            body = resp.json()
        except ValueError as exc:
            raise MCPError(
                f"MCP server {self.name!r} returned invalid JSON: {exc}"
            ) from exc

        matched, result = match_json_payload(body, req_id, self.name)
        if not matched:
            raise MCPError(
                f"MCP server {self.name!r} response missing id={req_id}"
            )
        return result

    def _notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = dict(params)
        self._post_jsonrpc(payload)
