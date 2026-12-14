"""Mocked unit tests for Streamable HTTP/SSE MCP transport, SSRF, and taint."""

from __future__ import annotations

import json
import socket
from typing import Any

import httpx
import pytest

from beyond.agent.loop import AgentLoop
from beyond.core.policy import TaintSource, decide
from beyond.core.types import ToolResult
from beyond.plugins.mcp_bridge import (
    MCPError,
    MCPHttpClient,
    load_mcp_tools,
    validate_mcp_url,
)
from beyond.tools.meta import get_tool_meta


def _public_resolver(host: str, port: int) -> list[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _private_resolver(ip: str) -> Any:
    def _resolve(host: str, port: int) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    return _resolve


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080/mcp",
        "http://localhost:3000/sse",
        "https://localhost:8443/mcp",
        "http://[::1]:9000/mcp",
    ],
)
def test_validate_mcp_url_allows_localhost_by_default(url: str) -> None:
    assert validate_mcp_url(url) == url


@pytest.mark.parametrize(
    "url,domains",
    [
        ("", ()),
        ("ftp://localhost/mcp", ()),
        ("file:///etc/passwd", ()),
        ("http://user:pass@localhost/mcp", ()),
        ("http://example.com/mcp", ("example.com",)),
        ("https://example.com/mcp", ()),
        ("https://evil.com/mcp", ("example.com",)),
        ("https://localhost.evil.com/mcp", ("example.com",)),
        ("https://127.0.0.1.nip.io/mcp", ("example.com",)),
    ],
)
def test_validate_mcp_url_rejects_disallowed_urls(url: str, domains: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        validate_mcp_url(url, allowed_domains=domains, resolver=_public_resolver)


@pytest.mark.parametrize("private_ip", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "192.168.1.1", "::1"])
def test_validate_mcp_url_blocks_ssrf_private_dns(private_ip: str) -> None:
    with pytest.raises(ValueError, match="Blocked"):
        validate_mcp_url(
            "https://mcp.example.com/mcp",
            allowed_domains=("mcp.example.com",),
            resolver=_private_resolver(private_ip),
        )


def test_validate_mcp_url_allows_allowlisted_https_public() -> None:
    url = "https://api.example.com/mcp"
    assert validate_mcp_url(url, allowed_domains=("*.example.com",), resolver=_public_resolver) == url


def test_http_client_json_handshake_session_and_close() -> None:
    seen_requests: list[tuple[str, str | None, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        session = request.headers.get("mcp-session-id")
        if request.method == "DELETE":
            seen_requests.append(("DELETE", session, None))
            return httpx.Response(204)

        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        req_id = body.get("id")
        seen_requests.append((method, session, body))

        if method == "initialize":
            return httpx.Response(
                200,
                headers={"mcp-session-id": "sess-42", "content-type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "http-mcp", "version": "2.0"},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            cursor = (body.get("params") or {}).get("cursor")
            res = (
                {"tools": [{"name": "t1"}], "nextCursor": "c2"}
                if cursor is None
                else {"tools": [{"name": "t2"}]}
            )
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": res})
        if method == "tools/call":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": "hello-http"}]},
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with MCPHttpClient("local-http", "http://127.0.0.1:8080/mcp", transport=transport) as client:
        init_res = client.initialize()
        assert init_res["serverInfo"]["name"] == "http-mcp"
        tools = client.list_tools()
        assert [t["name"] for t in tools] == ["t1", "t2"]
        assert client.call_tool("t1", {"x": 1}) == "hello-http"

    assert seen_requests[0][0] == "initialize"
    assert seen_requests[1][1] == "sess-42"
    assert seen_requests[-1] == ("DELETE", "sess-42", None)


def test_http_client_sse_stream_and_error_handling() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        req_id = body.get("id")
        if method == "initialize":
            sse_body = (
                ": keepalive\n\n"
                'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
                f'event: message\ndata: {{"jsonrpc":"2.0","id":{req_id},"result":{{"serverInfo":{{"name":"sse-srv"}}}}}}\n\n'
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=sse_body,
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/call":
            tool_name = (body.get("params") or {}).get("name")
            if tool_name == "fail_rpc":
                sse_err = f'data: {{"jsonrpc":"2.0","id":{req_id},"error":{{"message":"Bad params"}}}}\n\n'
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_err)
            if tool_name == "eof_sse":
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=": only comment\n\n")
            return httpx.Response(500)
        return httpx.Response(404)

    client = MCPHttpClient("sse", "http://localhost:9000/sse", transport=httpx.MockTransport(handler))
    with client:
        assert client.initialize()["serverInfo"]["name"] == "sse-srv"
        with pytest.raises(MCPError, match="Bad params"):
            client.call_tool("fail_rpc")
        with pytest.raises(MCPError, match="SSE stream ended"):
            client.call_tool("eof_sse")
        with pytest.raises(MCPError, match="HTTP 500"):
            client.call_tool("server_500")


def test_load_mcp_tools_http_and_taint_source_mcp() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        req_id = body.get("id")
        if method == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {}})
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "fetch-doc", "description": "Fetch."}]}},
            )
        if method == "tools/call":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "untrusted-data"}]}},
            )
        return httpx.Response(404)

    def http_factory(**kwargs: Any) -> MCPHttpClient:
        return MCPHttpClient(**kwargs, transport=httpx.MockTransport(handler))

    config = {
        "blocked-remote": {"enabled": True, "transport": "http", "url": "http://evil.com/mcp"},
        "local-sse": {"enabled": True, "transport": "sse", "url": "http://127.0.0.1:7777/sse"},
    }
    clients, tools = load_mcp_tools(config, http_client_factory=http_factory)
    assert len(clients) == 1
    assert list(tools.keys()) == ["mcp_local_sse_fetch_doc"]

    fn = tools["mcp_local_sse_fetch_doc"]
    meta = get_tool_meta(fn)
    assert meta is not None
    assert meta.group == "mcp"
    assert meta.tier == 1
    assert getattr(fn, "taint_source", None) == TaintSource.MCP
    assert fn(id="1") == "untrusted-data"

    # Verify AgentLoop escalates taint to TaintSource.MCP and policy gates subsequent Tier 1 tools.
    loop = object.__new__(AgentLoop)
    taint = loop._update_taint(TaintSource.NONE, meta, ToolResult(name=meta.name, ok=True, output="untrusted-data"))
    assert taint == TaintSource.MCP
    decision = decide("write_note", tier=1, group="files", taint=taint, confirmed=False)
    assert decision.allowed is False
    assert decision.require_confirm is True
    assert decision.tainted is True

    for c in clients:
        c.close()
