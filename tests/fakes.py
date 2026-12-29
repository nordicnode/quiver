"""In-process MCP servers with tool lists a test controls."""

from __future__ import annotations

import json
from typing import Any

import mcp_types as types
from mcp.server.lowlevel.server import Server

from quiver.config import ServerConfig


class FakeServer:
    """A server whose tools are plain dicts: {name, description, inputSchema?, title?, annotations?}."""

    def __init__(self, name: str, tools: list[dict[str, Any]]) -> None:
        self.name = name
        self.tools = list(tools)
        self.calls: list[tuple[str, dict]] = []

    def _tool(self, t: dict[str, Any]):
        return types.Tool.model_validate({"inputSchema": {"type": "object", "properties": {}}, **t})

    def server(self) -> Server:
        async def on_list_tools(ctx, params):
            return types.ListToolsResult(tools=[self._tool(t) for t in self.tools])

        async def on_call_tool(ctx, params):
            self.calls.append((params.name, params.arguments or {}))
            return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(
                {"tool": params.name, "arguments": params.arguments or {}}))])

        return Server(f"fake-{self.name}", on_list_tools=on_list_tools, on_call_tool=on_call_tool)

    def config(self) -> ServerConfig:
        return ServerConfig(name=self.name, instance=self.server())
