"""Plugin and MCP integration package for Beyond."""

from beyond.plugins.mcp_bridge import MCPStdioClient, load_mcp_tools

__all__ = [
    "MCPStdioClient",
    "load_mcp_tools",
]
