"""The MCP face of the gateway.

What a client sees in ``tools/list``:

* five meta-tools that work in every MCP client:
  ``quiver_find_tools``, ``quiver_call``, ``quiver_result``, ``quiver_catalog``;
* in ``loadout`` mode, every tool the planner has loaded so far, appended in a stable
  order (clients that honour ``list_changed`` see them appear; others use ``quiver_call``);
* in ``all`` mode, every upstream tool (plain aggregation, for comparison and debugging).
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from mcp.server import MCPServer
from mcp.server.lowlevel.server import NotificationOptions
from mcp.server.mcpserver import Context
from mcp_types import CallToolResult, ToolAnnotations
from mcp_types import Tool as MCPTool

from quiver import __version__
from quiver.config import Config
from quiver.gateway import Gateway, short_description, slim_schema

log = logging.getLogger(__name__)

INSTRUCTIONS = """\
Quiver connects you to many tool servers through one small surface.

1. Before starting a task, call quiver_find_tools with the WHOLE task in plain words \
(all the steps, not just the first). It returns every tool the task is likely to need, \
with input schemas.
2. Call those tools directly if they appear in your tool list; otherwise call them with \
quiver_call(tool, arguments).
3. To chain several calls without reading every intermediate result, use quiver_pipeline.
4. Large results are trimmed. When a result gives a handle, use quiver_result to page \
through or search the full result instead of calling the tool again.
5. If you need something the loadout lacks, call quiver_find_tools again for that step.
"""

META = {"quiver_find_tools", "quiver_call", "quiver_result", "quiver_catalog", "quiver_pipeline"}


def _text(obj: Any) -> str:
    return obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, indent=1)


class QuiverServer(MCPServer):
    def __init__(self, config: Config, gateway: Gateway | None = None) -> None:
        self.gateway = gateway or Gateway(config)

        @asynccontextmanager
        async def lifespan(_server: MCPServer):
            async with self.gateway:
                yield {}

        super().__init__(
            name="quiver",
            title="Quiver tool gateway",
            instructions=INSTRUCTIONS,
            version=__version__,
            lifespan=lifespan,
            log_level=None,
        )
        low = self._lowlevel_server
        original = low.create_initialization_options

        def with_list_changed(notification_options=None, *a, **k):
            return original(notification_options or NotificationOptions(tools_changed=True), *a, **k)

        low.create_initialization_options = with_list_changed  # type: ignore[method-assign]
        self._register_meta_tools()

    # ---------- meta-tools ----------
    def _register_meta_tools(self) -> None:
        gw = self.gateway
        notified = [0]  # catalog generation the client was last told about

        async def sync(ctx: Context) -> None:
            """Upstream changes (a server's tools changed, it went down or came back) happen
            outside any request; tell the client on its next one."""
            if gw.generation != notified[0]:
                notified[0] = gw.generation
                await _notify(ctx)

        @self.tool(
            name="quiver_find_tools",
            annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
            description=(
                "Find every tool needed for a task. Describe the WHOLE task in plain words, including later "
                "steps (e.g. 'find the failing test in the repo, fix it, and open a pull request'). Returns "
                "the tools with their input schemas and loads them into your tool list."
            ),
        )
        async def quiver_find_tools(task: str, ctx: Context, max_tools: int | None = None, explain: bool = False) -> str:
            # None: settings.max_tools (Gateway.find applies it)
            out = await gw.find(task, max_tools=max_tools, explain=explain)
            if out.get("loaded"):
                await _notify(ctx)
            await sync(ctx)
            return _text(out)

        @self.tool(
            name="quiver_call",
            description=(
                "Call any tool found with quiver_find_tools, by its exact name, with arguments matching its "
                "input schema. Use this when the tool is not directly in your tool list."
            ),
        )
        async def quiver_call(tool: str, ctx: Context, arguments: dict[str, Any] | None = None) -> CallToolResult:
            before = len(gw.loadout)
            outcome = await gw.call(tool, arguments)
            if len(gw.loadout) != before:
                await _notify(ctx)
            await sync(ctx)
            return CallToolResult.model_validate(outcome.result)

        @self.tool(
            name="quiver_pipeline",
            description=(
                "Run several tool calls in one go. steps is a list of {tool, arguments}. An argument value "
                "like \"$1.result.0.event_id\" uses step 1's output (steps count from 1, list items by index). "
                "Only the last step's output comes back unless return_all is true. Stops at the first error."
            ),
        )
        async def quiver_pipeline(steps: list[dict[str, Any]], ctx: Context, return_all: bool = False) -> CallToolResult:
            from quiver.pipeline import PipelineError, run_pipeline

            before = len(gw.loadout)
            try:
                report, last = await run_pipeline(gw, steps, return_all=return_all)
            except PipelineError as e:
                return CallToolResult(content=[{"type": "text", "text": str(e)}], is_error=True)
            if len(gw.loadout) != before:
                await _notify(ctx)
            failed = any(not r.get("ok", False) for r in report)
            content = [{"type": "text", "text": json.dumps({"steps": report}, ensure_ascii=False)}]
            if last and not failed and not return_all:
                content += last.get("content", [])
            return CallToolResult.model_validate({"content": content, "isError": failed})

        @self.tool(
            name="quiver_result",
            annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
            description=(
                "Read a stored full result that was trimmed. Give the handle; page with offset/length, or "
                "pass grep to get only the lines that mention those words."
            ),
        )
        async def quiver_result(handle: str, offset: int = 0, length: int = 12000, grep: str | None = None) -> str:
            return gw.reducer.fetch(handle, offset=max(0, offset), length=max(200, min(length, 50_000)), grep=grep)

        @self.tool(
            name="quiver_catalog",
            annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
            description=(
                "Overview of connected servers and their health. Pass a server name to list its tools "
                "(names and one-line summaries only)."
            ),
        )
        async def quiver_catalog(server: str | None = None) -> str:
            out = gw.catalog_overview(server)
            if not server:
                out["loadout"] = gw.loadout
                out["shortcut_candidates"] = gw.shortcuts()
            return _text(out)

    # ---------- proxied tools ----------
    def _exposed(self) -> list[str]:
        mode = self.gateway.config.settings.expose
        if mode == "all":
            return self.gateway.catalog.names()
        if mode == "loadout":
            return list(self.gateway.loadout)
        return []

    async def list_tools(self) -> list[MCPTool]:
        tools = await super().list_tools()
        for q in self._exposed():
            rec = self.gateway.catalog.get(q)
            if rec is None or q in META:
                continue
            ann = None
            if rec.annotations:
                try:
                    ann = ToolAnnotations.model_validate(rec.annotations)
                except Exception:
                    ann = None
            tools.append(
                MCPTool(
                    name=q,
                    title=rec.title,
                    description=f"[{rec.server}] {short_description(rec)}",
                    input_schema=slim_schema(rec.input_schema),
                    annotations=ann,
                )
            )
        return tools

    def _tool_input_schema(self, name: str) -> dict[str, Any] | None:
        if name not in META:
            rec = self.gateway.catalog.get(name)
            if rec is not None:
                return rec.input_schema
        return super()._tool_input_schema(name)

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Context | None = None):
        if name not in META and self.gateway.catalog.get(name) is not None:
            outcome = await self.gateway.call(name, arguments)
            return CallToolResult.model_validate(outcome.result)
        return await super().call_tool(name, arguments, context)


async def _notify(ctx: Context) -> None:
    """Tell the client its tool list changed, on both protocol eras."""
    try:
        await ctx.notify_tools_changed()  # 2026-07-28: subscriptions/listen streams
    except Exception as e:
        log.debug("notify_tools_changed unavailable: %s", e)
    try:
        await ctx.request_context.session.send_tool_list_changed()  # handshake era
    except Exception as e:
        log.debug("send_tool_list_changed unavailable: %s", e)
