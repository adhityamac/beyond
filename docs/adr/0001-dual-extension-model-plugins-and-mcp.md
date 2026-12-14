# Keep Local Plugins and External MCP Servers as Distinct Extension Models

Beyond supports both local `Plugin` bundles (`manifest.toml`) and external `MCP Server` processes/endpoints (`mcp_bridge.py`) under a unified `core/policy.py` safety layer, rather than collapsing all extensions into MCP-only.

## Considered Options

- **MCP-only**: Deprecate `PluginManifest` and require every extension to run as an external MCP server. This adds process/IPC overhead for tight in-process Windows/tool integrations and discards the existing `ALLOWED_PERMISSIONS` manifest model.
- **Dual model (chosen)**: Local `Plugin` bundles register `@tool`s gated by `manifest.permissions`, while external `MCP Server`s connect over `stdio` or `HTTP/SSE` and carry `TaintSource.MCP` taint.

## Consequences

- `core/policy.py` must enforce both manifest permission scopes (for `Plugin` tools) and `TaintSource.MCP` taint rules (for `MCP Server` tools).
- Future extensions choose between tight local integration (`Plugin`) or process/network isolation (`MCP Server`).
