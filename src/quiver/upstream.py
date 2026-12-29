"""Connections to the real (upstream) MCP servers behind the gateway."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Self

import anyio
from mcp import Client, StdioServerParameters

from quiver.catalog import ToolRecord
from quiver.config import ServerConfig

log = logging.getLogger(__name__)


@dataclass
class Upstream:
    config: ServerConfig
    client: Client | None = None
    error: str | None = None
    tools: list[ToolRecord] = field(default_factory=list)
    lock: anyio.Lock = field(default_factory=anyio.Lock)

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def healthy(self) -> bool:
        return self.client is not None and self.error is None


def _target(cfg: ServerConfig) -> Any:
    match cfg.kind:
        case "inprocess":
            return cfg.instance
        case "stdio":
            return StdioServerParameters(command=cfg.command, args=cfg.args, env=cfg.env or None, cwd=cfg.cwd)
        case "http":
            if not cfg.headers:
                return cfg.url
            import httpx2  # bundled with mcp
            from mcp.client.streamable_http import streamable_http_client

            class _Transport:
                def __init__(self) -> None:
                    self._cm = None

                async def __aenter__(self):
                    self._http = httpx2.AsyncClient(headers=cfg.headers, timeout=httpx2.Timeout(30, read=300))
                    await self._http.__aenter__()
                    self._cm = streamable_http_client(cfg.url, http_client=self._http)
                    return await self._cm.__aenter__()

                async def __aexit__(self, *exc):
                    await self._cm.__aexit__(*exc)
                    await self._http.__aexit__(*exc)

            return _Transport()
    raise ValueError(cfg.kind)


def _to_record(server: str, tool: Any) -> ToolRecord:
    d = tool.model_dump(by_alias=True, exclude_none=True)
    return ToolRecord(
        server=server,
        name=d["name"],
        description=d.get("description", "") or "",
        input_schema=d.get("inputSchema") or {"type": "object", "properties": {}},
        output_schema=d.get("outputSchema"),
        annotations=d.get("annotations"),
        title=d.get("title") or (d.get("annotations") or {}).get("title"),
    )


class UpstreamPool:
    """Connects every upstream in parallel.

    Each upstream gets an owner task that enters its client, signals ready, and holds the
    connection open until shutdown. That keeps each client's cancel scopes inside one task
    (which anyio requires) while a slow server never delays the others. Calls are made from
    any task; only connect and disconnect happen in the owner.
    """

    def __init__(self, configs: list[ServerConfig], call_timeout_s: float = 120.0, start_timeout_s: float = 60.0) -> None:
        self.upstreams = {c.name: Upstream(c) for c in configs if c.enabled}
        self.call_timeout_s = call_timeout_s
        self.start_timeout_s = start_timeout_s
        self._tg = None
        self._stop = anyio.Event()

    async def __aenter__(self) -> Self:
        self._tg = anyio.create_task_group()
        await self._tg.__aenter__()
        ready = []
        for up in self.upstreams.values():
            ev = anyio.Event()
            ready.append(ev)
            self._tg.start_soon(self._own, up, ev)
        with anyio.move_on_after(self.start_timeout_s):
            for ev in ready:
                await ev.wait()
        for up in self.upstreams.values():
            if up.client is None and up.error is None:
                up.error = f"did not start within {self.start_timeout_s:.0f}s"
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._stop.set()
        assert self._tg is not None
        self._tg.cancel_scope.cancel()
        await self._tg.__aexit__(None, None, None)

    async def _own(self, up: Upstream, ready: anyio.Event) -> None:
        try:
            client = Client(_target(up.config), raise_exceptions=up.config.kind == "inprocess")
            async with client:
                up.client = client
                try:
                    await self.refresh(up)
                except Exception as e:
                    up.error = f"{type(e).__name__}: {e}"
                ready.set()
                await self._stop.wait()
        except Exception as e:  # one broken server must not take the gateway down
            up.error = f"{type(e).__name__}: {e}"
            log.warning("upstream %s failed to start: %s", up.name, up.error)
        finally:
            up.client = None if self._stop.is_set() else up.client
            ready.set()

    async def refresh(self, up: Upstream) -> list[ToolRecord]:
        assert up.client is not None
        records: list[ToolRecord] = []
        cursor = None
        while True:
            res = await up.client.list_tools(cursor=cursor, cache_mode="refresh") if cursor else await up.client.list_tools()
            records.extend(_to_record(up.name, t) for t in res.tools)
            cursor = getattr(res, "next_cursor", None)
            if not cursor:
                break
        up.tools = records
        up.error = None
        return records

    def all_tools(self) -> list[ToolRecord]:
        return [t for up in self.upstreams.values() for t in up.tools]

    async def call(self, server: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        up = self.upstreams.get(server)
        if up is None or up.client is None:
            reason = up.error if up else "unknown server"
            return {"content": [{"type": "text", "text": f"Server {server!r} is unavailable: {reason}"}], "isError": True}
        with anyio.fail_after(self.call_timeout_s):
            res = await up.client.call_tool(tool, arguments)
        return res.model_dump(by_alias=True, exclude_none=True)

    def status(self) -> list[dict[str, Any]]:
        return [
            {"server": up.name, "kind": up.config.kind, "healthy": up.healthy, "tools": len(up.tools), "error": up.error}
            for up in self.upstreams.values()
        ]
