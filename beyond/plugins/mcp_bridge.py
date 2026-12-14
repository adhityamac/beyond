"""Stdio MCP (Model Context Protocol) client and tool loader for Beyond."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

__all__ = [
    "MCPError",
    "MCPStdioClient",
    "load_mcp_tools",
]

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2024-11-05"
_NON_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]")


class MCPError(RuntimeError):
    """Raised when an MCP server fails to start, communicate, or execute a tool."""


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


class MCPStdioClient:
    """Thread-safe JSON-RPC 2.0 client for a single stdio MCP server."""

    def __init__(
        self,
        name: str,
        command: str,
        args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        timeout: float = 15.0,
        proc_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.name = name
        self.command = command
        self.args = tuple(args or ())
        self.env = dict(env) if env is not None else None
        self.timeout = float(timeout)
        self._proc_factory = proc_factory or subprocess.Popen
        self._lock = threading.RLock()
        self._next_id = 0
        self._proc: Any = None
        self._initialized = False
        self.server_info: dict[str, Any] = {}
        self.capabilities: dict[str, Any] = {}

    def __enter__(self) -> MCPStdioClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        """Spawn the MCP server subprocess if it is not already running."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return

            cmd = [self.command, *self.args]
            merged_env = {**os.environ, **self.env} if self.env is not None else None
            proc = self._proc_factory(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=merged_env,
            )
            if getattr(proc, "stdin", None) is None or getattr(proc, "stdout", None) is None:
                self._terminate_proc(proc)
                raise MCPError(f"MCP server {self.name!r} did not expose stdin/stdout pipes")

            self._proc = proc
            self._initialized = False

    def initialize(self) -> dict[str, Any]:
        """Perform the MCP ``initialize`` handshake and send ``notifications/initialized``."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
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
        """Close pipes and terminate the MCP server subprocess."""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._initialized = False
            if proc is not None:
                self._terminate_proc(proc)

    def _next_request_id(self) -> int:
        with self._lock:
            self._next_id += 1
            return self._next_id

    def _send_message(self, payload: Mapping[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise MCPError(f"MCP server {self.name!r} is not running")
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        proc.stdin.write(line)
        proc.stdin.flush()

    def _readline_with_timeout(self, deadline: float) -> str:
        proc = self._proc
        if proc is None:
            raise MCPError(f"MCP server {self.name!r} is not running")

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MCPError(f"MCP server {self.name!r} timed out after {self.timeout}s")

        holder: dict[str, Any] = {}

        def _read() -> None:
            try:
                holder["line"] = proc.stdout.readline()
            except Exception as exc:  # pragma: no cover - defensive pipe guard
                holder["error"] = exc

        reader = threading.Thread(target=_read, daemon=True)
        reader.start()
        reader.join(timeout=remaining)
        if reader.is_alive():
            raise MCPError(f"MCP server {self.name!r} timed out after {self.timeout}s")
        if "error" in holder:
            raise MCPError(f"MCP server {self.name!r} read failed: {holder['error']}")
        return str(holder.get("line", ""))

    def _read_response(self, expected_id: int) -> Any:
        deadline = time.monotonic() + self.timeout
        while True:
            raw_line = self._readline_with_timeout(deadline)
            if raw_line == "":
                raise MCPError(f"MCP server {self.name!r} closed stdout unexpectedly")

            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError:
                logger.debug("Ignoring non-JSON line from MCP server %r: %s", self.name, stripped)
                continue

            if not isinstance(msg, Mapping):
                continue

            # Ignore server notifications (no id) or out-of-band responses.
            if msg.get("id") != expected_id:
                continue

            if msg.get("error") is not None:
                err = msg["error"]
                if isinstance(err, Mapping):
                    err_msg = err.get("message") or json.dumps(err)
                else:
                    err_msg = str(err)
                raise MCPError(f"MCP server {self.name!r} error: {err_msg}")

            return msg.get("result", {})

    def _request(self, method: str, params: Mapping[str, Any] | None = None) -> Any:
        req_id = self._next_request_id()
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = dict(params)
        self._send_message(payload)
        return self._read_response(req_id)

    def _notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": method,
        }
        if params is not None:
            payload["params"] = dict(params)
        self._send_message(payload)

    @staticmethod
    def _terminate_proc(proc: Any) -> None:
        for stream_name in ("stdin", "stdout", "stderr"):
            stream = getattr(proc, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        except Exception:
            pass


def _make_tool_wrapper(
    client: MCPStdioClient,
    tool_name: str,
    fn_name: str,
    description: str,
) -> Callable[..., str]:
    def _mcp_tool(**kwargs: Any) -> str:
        return client.call_tool(tool_name, kwargs)

    _mcp_tool.__name__ = fn_name
    _mcp_tool.__qualname__ = fn_name
    _mcp_tool.__doc__ = description or f"MCP tool {tool_name}"
    return _mcp_tool


def load_mcp_tools(
    servers_config: Mapping[str, Mapping[str, Any]],
    client_factory: Callable[..., MCPStdioClient] | None = None,
) -> tuple[list[MCPStdioClient], dict[str, Callable[..., str]]]:
    """Connect enabled MCP servers, discover tools, and wrap them as Python callables.

    Server startup or discovery failures are isolated and logged so Beyond can
    continue running with any healthy servers.
    """
    factory = client_factory or MCPStdioClient
    clients: list[MCPStdioClient] = []
    tools: dict[str, Callable[..., str]] = {}

    for server_name, raw_cfg in servers_config.items():
        if not isinstance(raw_cfg, Mapping):
            continue
        if not bool(raw_cfg.get("enabled", True)):
            continue

        command = str(raw_cfg.get("command") or "").strip()
        if not command:
            logger.warning("Skipping MCP server %r: missing command", server_name)
            continue

        args = tuple(str(a) for a in (raw_cfg.get("args") or ()))
        raw_env = raw_cfg.get("env")
        env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, Mapping) else None
        timeout = float(raw_cfg.get("timeout", 15.0))

        client: MCPStdioClient | None = None
        try:
            client = factory(
                name=server_name,
                command=command,
                args=args,
                env=env,
                timeout=timeout,
            )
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
            )

    return clients, tools
