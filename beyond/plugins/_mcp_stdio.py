"""Stdio MCP (Model Context Protocol) client for Beyond."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from beyond.plugins._mcp_common import (
    MCP_PROTOCOL_VERSION,
    MCPError,
    _extract_tool_text,
)

logger = logging.getLogger(__name__)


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

            if msg.get("id") != expected_id:
                continue

            if msg.get("error") is not None:
                err = msg["error"]
                err_msg = err.get("message") or json.dumps(err) if isinstance(err, Mapping) else str(err)
                raise MCPError(f"MCP server {self.name!r} error: {err_msg}")

            return msg.get("result", {})

    def _request(self, method: str, params: Mapping[str, Any] | None = None) -> Any:
        req_id = self._next_request_id()
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = dict(params)
        self._send_message(payload)
        return self._read_response(req_id)

    def _notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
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
