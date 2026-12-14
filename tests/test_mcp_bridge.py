"""Mocked unit tests for beyond.plugins.mcp_bridge."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from beyond.plugins import MCPStdioClient, load_mcp_tools
from beyond.plugins.mcp_bridge import MCPError


class _FakeStream:
    """In-memory line-oriented stream for mocked subprocess stdin/stdout/stderr."""

    def __init__(self, on_write: Callable[[str], None] | None = None) -> None:
        self._on_write = on_write
        self._lines: queue.Queue[str] = queue.Queue()
        self.written: list[str] = []
        self.closed = False

    def write(self, data: str) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        self.written.append(data)
        if self._on_write is not None:
            self._on_write(data)
        return len(data)

    def flush(self) -> None:
        pass

    def push_line(self, line: str) -> None:
        self._lines.put(line)

    def readline(self) -> str:
        if self.closed:
            return ""
        return self._lines.get()

    def close(self) -> None:
        self.closed = True
        self._lines.put("")


class _FakeProcess:
    """Mocked subprocess.Popen-compatible object."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any], _FakeStream], None] | None = None,
        *,
        terminate_timeout: bool = False,
    ) -> None:
        self.stdin = _FakeStream(on_write=self._handle_write)
        self.stdout = _FakeStream()
        self.stderr = _FakeStream()
        self._handler = handler
        self._terminate_timeout = terminate_timeout
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        self.wait_calls: list[float | None] = []

    def _handle_write(self, raw: str) -> None:
        if self._handler is None:
            return
        for line in raw.splitlines():
            if not line.strip():
                continue
            msg = json.loads(line)
            self._handler(msg, self.stdout)

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if not self._terminate_timeout:
            self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls.append(timeout)
        if self._terminate_timeout and not self.killed:
            raise TimeoutError("timed out waiting for process")
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def _make_standard_handler(
    tools: list[dict[str, Any]] | None = None,
) -> Callable[[dict[str, Any], _FakeStream], None]:
    tool_list = tools if tools is not None else [
        {
            "name": "read-file",
            "description": "Read a file from disk.",
            "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
    ]

    def _handler(msg: dict[str, Any], stdout: _FakeStream) -> None:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            stdout.push_line(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "mock-mcp", "version": "1.0.0"},
                        },
                    }
                )
                + "\n"
            )
        elif method == "notifications/initialized":
            return
        elif method == "tools/list":
            stdout.push_line(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"tools": tool_list},
                    }
                )
                + "\n"
            )
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            stdout.push_line(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"{name}:{json.dumps(args, sort_keys=True)}"}],
                            "isError": False,
                        },
                    }
                )
                + "\n"
            )

    return _handler


def test_initialize_list_and_call_handshake() -> None:
    procs: list[_FakeProcess] = []

    def factory(*args: Any, **kwargs: Any) -> _FakeProcess:
        proc = _FakeProcess(_make_standard_handler())
        procs.append(proc)
        return proc

    client = MCPStdioClient(
        name="fs",
        command="npx",
        args=("-y", "mock-server"),
        env={"MCP_TOKEN": "abc"},
        timeout=2.0,
        proc_factory=factory,
    )
    client.start()
    init_res = client.initialize()
    assert init_res["serverInfo"]["name"] == "mock-mcp"
    assert client.server_info == {"name": "mock-mcp", "version": "1.0.0"}
    assert client.capabilities == {"tools": {}}

    tools = client.list_tools()
    assert len(tools) == 1
    assert tools[0]["name"] == "read-file"

    output = client.call_tool("read-file", {"path": "notes.txt"})
    assert output == 'read-file:{"path": "notes.txt"}'

    # Verify monotonic request IDs and initialized notification
    sent = [json.loads(line) for chunk in procs[0].stdin.written for line in chunk.splitlines() if line]
    assert [m.get("method") for m in sent] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
    ]
    assert [m["id"] for m in sent if "id" in m] == [1, 2, 3]
    assert "id" not in sent[1]

    client.close()
    assert procs[0].terminated is True
    assert procs[0].stdin.closed is True
    assert procs[0].stdout.closed is True
    assert procs[0].stderr.closed is True


def test_list_tools_pagination_and_notifications_skipped() -> None:
    def handler(msg: dict[str, Any], stdout: _FakeStream) -> None:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            stdout.push_line("\n")
            stdout.push_line("not json banner\n")
            stdout.push_line(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress"}) + "\n")
            stdout.push_line(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}}) + "\n")
        elif method == "tools/list":
            cursor = (msg.get("params") or {}).get("cursor")
            if cursor is None:
                stdout.push_line(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {"tools": [{"name": "t1"}], "nextCursor": "p2"},
                        }
                    )
                    + "\n"
                )
            else:
                stdout.push_line(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {"tools": [{"name": "t2"}]},
                        }
                    )
                    + "\n"
                )

    client = MCPStdioClient("paginated", "cmd", timeout=2.0, proc_factory=lambda *a, **kw: _FakeProcess(handler))
    with client:
        tools = client.list_tools()
        assert [t["name"] for t in tools] == ["t1", "t2"]


def test_jsonrpc_error_and_tool_is_error_raise_mcp_error() -> None:
    def handler(msg: dict[str, Any], stdout: _FakeStream) -> None:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            stdout.push_line(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}}) + "\n")
        elif method == "tools/call":
            name = (msg.get("params") or {}).get("name")
            if name == "rpc_fail":
                stdout.push_line(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32601, "message": "Method not found"},
                        }
                    )
                    + "\n"
                )
            else:
                stdout.push_line(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": "Permission denied"}],
                                "isError": True,
                            },
                        }
                    )
                    + "\n"
                )

    client = MCPStdioClient("err", "cmd", timeout=2.0, proc_factory=lambda *a, **kw: _FakeProcess(handler))
    with client:
        with pytest.raises(MCPError, match="Method not found"):
            client.call_tool("rpc_fail")
        with pytest.raises(MCPError, match="Permission denied"):
            client.call_tool("tool_fail")


def test_timeout_and_eof_errors() -> None:
    # Timeout: handler never writes a response
    slow_proc = _FakeProcess(handler=None)
    client_timeout = MCPStdioClient("slow", "cmd", timeout=0.05, proc_factory=lambda *a, **kw: slow_proc)
    with pytest.raises(MCPError, match="timed out"):
        client_timeout.initialize()
    client_timeout.close()

    # EOF: stdout closes immediately
    def eof_handler(msg: dict[str, Any], stdout: _FakeStream) -> None:
        stdout.close()

    client_eof = MCPStdioClient("eof", "cmd", timeout=1.0, proc_factory=lambda *a, **kw: _FakeProcess(eof_handler))
    with pytest.raises(MCPError, match="closed stdout unexpectedly"):
        client_eof.initialize()
    client_eof.close()


def test_close_kills_unresponsive_process_and_is_idempotent() -> None:
    proc = _FakeProcess(_make_standard_handler(), terminate_timeout=True)
    client = MCPStdioClient("hung", "cmd", timeout=1.0, proc_factory=lambda *a, **kw: proc)
    client.start()
    client.close()
    assert proc.terminated is True
    assert proc.killed is True
    # Second close is a safe no-op
    client.close()


def test_thread_safe_concurrent_calls() -> None:
    def handler(msg: dict[str, Any], stdout: _FakeStream) -> None:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            stdout.push_line(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}}) + "\n")
        elif method == "tools/call":
            time.sleep(0.01)
            val = (msg.get("params") or {}).get("arguments", {}).get("n")
            stdout.push_line(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": f"ok:{val}"}]},
                    }
                )
                + "\n"
            )

    client = MCPStdioClient("concurrent", "cmd", timeout=2.0, proc_factory=lambda *a, **kw: _FakeProcess(handler))
    client.initialize()
    results: dict[int, str] = {}
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            results[idx] = client.call_tool("echo", {"n": idx})
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    assert results == {i: f"ok:{i}" for i in range(6)}
    client.close()


def test_load_mcp_tools_skips_disabled_and_isolates_failures() -> None:
    created: dict[str, _FakeProcess] = {}
    closed_clients: list[str] = []

    class _TrackingClient(MCPStdioClient):
        def close(self) -> None:
            closed_clients.append(self.name)
            super().close()

    def client_factory(
        name: str,
        command: str,
        args: tuple[str, ...] = (),
        env: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> MCPStdioClient:
        if name == "broken":
            def fail_proc(*a: Any, **kw: Any) -> _FakeProcess:
                raise OSError("spawn failed")

            return _TrackingClient(name=name, command=command, args=args, env=env, timeout=timeout, proc_factory=fail_proc)

        proc = _FakeProcess(
            _make_standard_handler(
                tools=[
                    {
                        "name": "search-docs",
                        "description": "Search local documentation.",
                    }
                ]
            )
        )
        created[name] = proc
        return _TrackingClient(name=name, command=command, args=args, env=env, timeout=timeout, proc_factory=lambda *a, **kw: proc)

    config = {
        "disabled-srv": {"enabled": False, "command": "node", "args": ["srv.js"]},
        "missing-cmd": {"enabled": True, "command": ""},
        "broken": {"enabled": True, "command": "nonexistent"},
        "my-server": {"enabled": True, "command": "npx", "args": ["-y", "docs-mcp"]},
    }

    clients, tools = load_mcp_tools(config, client_factory=client_factory)

    assert "disabled-srv" not in created
    assert "broken" in closed_clients
    assert len(clients) == 1
    assert clients[0].name == "my-server"

    assert list(tools.keys()) == ["mcp_my_server_search_docs"]
    fn = tools["mcp_my_server_search_docs"]
    assert fn.__name__ == "mcp_my_server_search_docs"
    assert fn.__doc__ == "Search local documentation."
    assert getattr(fn, "taint_source", None) == "mcp"
    assert fn._tool_meta.group == "mcp"
    assert fn(query="beyond") == 'search-docs:{"query": "beyond"}'

    for c in clients:
        c.close()
    assert created["my-server"].terminated is True
