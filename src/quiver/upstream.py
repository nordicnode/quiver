"""Connections to the real (upstream) MCP servers behind the gateway.

By default each upstream is supervised: a connection is "healthy" only while it answers
(heartbeat pings, and calls that come back), a dead connection is dropped and reopened with
exponential backoff, and a server's ``tools/list_changed`` (handshake-era notification or a
``subscriptions/listen`` event) makes the pool fetch the tool list again and tell the gateway,
which re-screens and re-checks every definition against its approval. One-shot CLI commands
use ``supervise=False``: the pool connects once and holds the connections until it closes,
with no heartbeat, change listener or reconnect loop.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Self

import anyio
import mcp_types
from mcp import Client, StdioServerParameters
from mcp.shared.exceptions import ConnectionClosedError

from quiver.catalog import ToolRecord
from quiver.config import ServerConfig
from quiver.environment import server_environment

log = logging.getLogger(__name__)


@dataclass
class Upstream:
    config: ServerConfig
    client: Client | None = None
    error: str | None = None
    tools: list[ToolRecord] = field(default_factory=list)
    lock: anyio.Lock = field(default_factory=anyio.Lock)
    state: str = "starting"  # starting | ready | down | stopped
    connects: int = 0  # successful connections so far (1 + reconnects)
    listening: bool = False  # a subscriptions/listen stream for tool changes is open
    stderr: StderrTail | None = field(default=None, repr=False)  # stdio servers only
    _lost: anyio.Event | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def healthy(self) -> bool:
        return self.client is not None and self.error is None and self.state == "ready"

    def mark_lost(self, why: str) -> None:
        """The connection is gone: stop routing calls to it and wake the supervisor."""
        if self.state == "ready":
            log.warning("upstream %s lost: %s", self.name, why)
        self.error = why
        self.state = "down"
        self.client = None  # route nothing more to it; the owner task closes it
        if self._lost is not None:
            self._lost.set()


class StderrTail:
    """The last lines a stdio server wrote to stderr, still passed through to Quiver's own
    stderr. Read by a thread from a pipe, so a server that floods it never blocks."""

    def __init__(self, name: str, keep: int = 40, sink: Any = None) -> None:
        self.name = name
        self.lines: deque[str] = deque(maxlen=keep)
        self.sink = sink if sink is not None else sys.stderr

    def open(self) -> Any:
        r, w = os.pipe()
        threading.Thread(target=self._pump, args=(r,), name=f"stderr-{self.name}", daemon=True).start()
        return os.fdopen(w, "w")

    def _pump(self, fd: int) -> None:
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                self.lines.append(line.rstrip("\n"))
                try:
                    self.sink.write(line)
                    self.sink.flush()
                except (OSError, ValueError):
                    pass  # our own stderr is gone (shutdown): keep the tail anyway

    def tail(self, n: int = 12, limit: int = 1500) -> str:
        text = "\n".join(list(self.lines)[-n:])
        return text[-limit:]


class _StdioTransport:
    """stdio_client with the server's stderr captured (StderrTail) and its environment built
    by quiver.environment."""

    def __init__(self, cfg: ServerConfig, stderr: StderrTail) -> None:
        self.params = StdioServerParameters(command=cfg.command, args=cfg.args, cwd=cfg.cwd,
                                            env=server_environment(cfg.env, cfg.inherit_env))
        self.stderr = stderr
        self._cm = None
        self._err = None

    async def __aenter__(self):
        from mcp.client.stdio import stdio_client

        self._err = self.stderr.open()
        self._cm = stdio_client(self.params, errlog=self._err)
        try:
            return await self._cm.__aenter__()
        except BaseException:
            self._err.close()
            raise

    async def __aexit__(self, *exc):
        try:
            return await self._cm.__aexit__(*exc)
        finally:
            self._err.close()  # the reader thread ends once the server's copy closes too


def _target(cfg: ServerConfig, stderr: StderrTail | None = None) -> Any:
    match cfg.kind:
        case "inprocess":
            return cfg.instance
        case "stdio":
            return _StdioTransport(cfg, stderr or StderrTail(cfg.name))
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


# Errors that mean the connection itself is gone (not that the tool failed).
CONNECTION_LOST = (ConnectionClosedError, anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream)


class UpstreamPool:
    """Connects every upstream in parallel and, when ``supervise`` is true, keeps each
    connection alive.

    Each upstream gets an owner task that enters its client, holds the connection while it
    is healthy, and reconnects with backoff when it is not. That keeps each client's cancel
    scopes inside one task (which anyio requires) while a slow or dead server never delays
    the others. Calls are made from any task; only connect and disconnect happen in the owner.

    With ``supervise=False`` (one-shot CLI commands) the owner connects once, lists the
    tools and holds the connection until the pool closes: no heartbeat, no change listener
    and no reconnect loop.

    ``on_change(upstream)`` (async, optional) runs whenever the set of tools the pool serves
    changes: a server came up or went down, or a refresh after ``list_changed`` found
    different definitions.
    """

    def __init__(
        self,
        configs: list[ServerConfig],
        call_timeout_s: float = 120.0,
        start_timeout_s: float = 60.0,
        heartbeat_s: float = 30.0,
        ping_timeout_s: float = 10.0,
        backoff_base_s: float = 1.0,
        backoff_max_s: float = 60.0,
        supervise: bool = True,
    ) -> None:
        self.upstreams = {c.name: Upstream(c) for c in configs if c.enabled}
        self.call_timeout_s = call_timeout_s
        self.start_timeout_s = start_timeout_s
        self.heartbeat_s = heartbeat_s
        self.ping_timeout_s = ping_timeout_s
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.supervise = supervise
        self.on_change: Callable[[Upstream], Awaitable[None]] | None = None
        self._tg = None
        self._stop = anyio.Event()
        self._serving = False  # startup is over: changes from now on are reported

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
                up.error = describe_failure(None, up.stderr, f"did not start within {self.start_timeout_s:.0f}s")
        self._serving = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._stop.set()
        assert self._tg is not None
        self._tg.cancel_scope.cancel()
        await self._tg.__aexit__(None, None, None)
        for up in self.upstreams.values():
            up.state = "stopped"

    # ---------------------------------------------------------------- supervision

    async def _own(self, up: Upstream, ready: anyio.Event) -> None:
        delay = self.backoff_base_s
        while not self._stop.is_set():
            lost = anyio.Event()
            up._lost = lost
            changes_in, changes_out = anyio.create_memory_object_stream[None](1)
            was_serving = False
            try:
                if up.config.kind == "stdio" and up.stderr is None:
                    up.stderr = StderrTail(up.name)
                client = Client(_target(up.config, up.stderr), raise_exceptions=up.config.kind == "inprocess",
                                message_handler=self._handler(up, changes_in))
                async with client:
                    old = _fingerprints(up.tools)
                    await self.refresh(up, client)
                    up.client, up.error, up.state = client, None, "ready"
                    up.connects += 1
                    was_serving = True
                    delay = self.backoff_base_s
                    ready.set()
                    if up.connects > 1:
                        log.info("upstream %s reconnected (%d tools)", up.name, len(up.tools))
                    if up.connects > 1 or old != _fingerprints(up.tools):
                        await self._changed(up)
                    if self.supervise:
                        async with anyio.create_task_group() as tg:
                            tg.start_soon(self._heartbeat, up, client)
                            tg.start_soon(self._listen, up, client, changes_in)
                            tg.start_soon(self._apply_changes, up, client, changes_out)
                            await lost.wait()
                            tg.cancel_scope.cancel()
                    else:
                        await self._stop.wait()  # one-shot: hold the connection until exit
            except Exception as e:  # one broken server must not take the gateway down
                if up.error is None or up.state != "down":
                    up.error = describe_failure(e, up.stderr)
            finally:
                up.client = None
                changes_in.close()
                changes_out.close()
            ready.set()
            if self._stop.is_set():
                break
            up.state = "down"
            up.error = up.error or "connection closed"
            if not self.supervise:
                break
            log.warning("upstream %s is down (%s); reconnecting in %.1fs", up.name, up.error, delay)
            if was_serving:
                await self._changed(up)  # its tools leave the catalog until it is back
            with anyio.move_on_after(delay):
                await self._stop.wait()
            delay = min(delay * 2, self.backoff_max_s)

    def _handler(self, up: Upstream, changes: Any):
        async def handle(message: Any) -> None:
            if isinstance(message, mcp_types.ToolListChangedNotification):
                _poke(changes)
            elif isinstance(message, Exception):
                log.debug("upstream %s transport error: %s", up.name, message)
            await anyio.lowlevel.checkpoint()

        return handle

    async def _heartbeat(self, up: Upstream, client: Client) -> None:
        """Liveness from the server's own answers: a ping that fails or times out means the
        connection is gone, even if no call has noticed yet."""
        while True:
            await anyio.sleep(self.heartbeat_s)
            try:
                with anyio.fail_after(self.ping_timeout_s):
                    await _probe(client)
            except Exception as e:
                up.mark_lost(f"heartbeat failed: {type(e).__name__}: {e}".rstrip(": "))
                return

    async def _listen(self, up: Upstream, client: Client, changes: Any) -> None:
        """2026-era servers announce list changes on a subscriptions/listen stream."""
        try:
            from mcp.client.subscriptions import ListenNotSupportedError
        except ImportError:  # pragma: no cover - older SDKs only have the notification
            return
        try:
            async with client.listen(tools_list_changed=True) as sub:
                if not sub.honored.tools_list_changed:
                    return
                up.listening = True
                _poke(changes)  # no replay: refetch once, for changes made before the stream opened
                async for _event in sub:
                    _poke(changes)
        except ListenNotSupportedError:
            return  # handshake era: the notifications/tools/list_changed handler covers it
        except Exception as e:
            log.debug("upstream %s: listen stream ended: %s", up.name, e)
        finally:
            up.listening = False

    async def _apply_changes(self, up: Upstream, client: Client, changes: Any) -> None:
        async for _ in changes:
            old = _fingerprints(up.tools)
            try:
                await self.refresh(up, client)
            except CONNECTION_LOST as e:
                up.mark_lost(f"{type(e).__name__}: {e}")
                return
            except Exception as e:
                log.warning("upstream %s: refreshing tools after list_changed failed: %s", up.name, e)
                continue
            if _fingerprints(up.tools) != old:
                log.info("upstream %s changed its tools", up.name)
                await self._changed(up)

    async def _changed(self, up: Upstream) -> None:
        if self.on_change is None or not self._serving:
            return  # during startup the owner of the pool reads all_tools() once it is up
        try:
            await self.on_change(up)
        except Exception:
            log.exception("handling a tool change on %s failed", up.name)

    # ---------------------------------------------------------------- tools and calls

    async def refresh(self, up: Upstream, client: Client | None = None) -> list[ToolRecord]:
        client = client or up.client
        assert client is not None
        records: list[ToolRecord] = []
        cursor = None
        while True:  # every page fresh: a cached first page would hide a change
            res = await client.list_tools(cursor=cursor, cache_mode="refresh")
            records.extend(_to_record(up.name, t) for t in res.tools)
            cursor = getattr(res, "next_cursor", None)
            if not cursor:
                break
        up.tools = records
        return records

    def all_tools(self) -> list[ToolRecord]:
        """Tools of the upstreams that are connected now."""
        return [t for up in self.upstreams.values() if up.client is not None for t in up.tools]

    async def call(self, server: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        up = self.upstreams.get(server)
        client = up.client if up else None
        if up is None or client is None:
            reason = (up.error or up.state) if up else "unknown server"
            extra = " Quiver is reconnecting to it." if self.supervise and up and up.state == "down" else ""
            return {"content": [{"type": "text", "text": f"Server {server!r} is unavailable: {reason}.{extra}"}],
                    "isError": True}
        try:
            with anyio.fail_after(self.call_timeout_s):
                res = await client.call_tool(tool, arguments)
        except CONNECTION_LOST as e:
            up.mark_lost(f"{type(e).__name__}: {e}")
            check = "Quiver is reconnecting; check" if self.supervise else "Check"
            return {"content": [{"type": "text", "text": (
                f"Server {server!r} lost its connection during this call, so it may or may not have run. "
                f"{check} the outcome before retrying anything that changes state.")}],
                "isError": True}
        return res.model_dump(by_alias=True, exclude_none=True)

    def status(self) -> list[dict[str, Any]]:
        return [
            {"server": up.name, "kind": up.config.kind, "healthy": up.healthy, "state": up.state,
             "tools": len(up.tools), "connects": up.connects, "error": up.error}
            for up in self.upstreams.values()
        ]


async def _probe(client: Client) -> None:
    """One request the server must answer, whichever protocol era it speaks: ``ping`` in the
    handshake era, a stateless ``server/discover`` from 2026-07-28 on (ping was removed)."""
    from mcp_types.version import MODERN_PROTOCOL_VERSIONS

    version = client.protocol_version
    if version in MODERN_PROTOCOL_VERSIONS:
        await client.session.send_discover(version)
    else:
        await client.session.send_ping()


def root_causes(e: BaseException) -> list[BaseException]:
    """The leaf exceptions of an exception group (TaskGroup failures), cancellations left out."""
    if isinstance(e, BaseExceptionGroup):
        out = [x for sub in e.exceptions for x in root_causes(sub)]
        return out or [e]
    if not isinstance(e, Exception):  # cancellation and other control flow
        return []
    return [e]


def describe_failure(e: BaseException | None, stderr: StderrTail | None, what: str = "") -> str:
    """One readable line for an upstream that failed: the real cause, not "unhandled errors
    in a TaskGroup", and the end of what the server wrote to stderr."""
    parts = [what] if what else []
    if e is not None:
        causes = root_causes(e) or [e]
        parts.append("; ".join(dict.fromkeys(f"{type(c).__name__}: {c}".rstrip(": ") for c in causes)))
    tail = stderr.tail() if stderr else ""
    if tail:
        parts.append(f"server stderr (last lines):\n{tail}")
    return " | ".join(parts) or "failed"


def _poke(changes: Any) -> None:
    try:
        changes.send_nowait(None)
    except (anyio.WouldBlock, anyio.ClosedResourceError, anyio.BrokenResourceError):
        pass  # a refresh is already pending (or the connection is closing)


def _fingerprints(tools: list[ToolRecord]) -> dict[str, str]:
    from quiver.security import definition_fingerprint

    return {t.name: definition_fingerprint(t) for t in tools}
