"""A content-addressed snapshot of every upstream's tool list, so one-shot CLI commands
(``quiver search``) don't have to start every server each time.

The gateway (``serve``, ``proxy``) always runs live; it only *writes* the snapshot, at startup
and whenever a server's tools change. ``quiver search`` reads it:

* each server's entry is keyed by a hash of how the server is launched (command, args, env,
  cwd, url, headers, env inheritance): change the config and that entry no longer matches;
* an entry older than ``max_age_s`` is stale;
* a change to the approvals file or to the settings that decide what is screened out
  (``allow_flagged``, ``pin_definitions``) makes every entry stale, so a search right after
  ``quiver approve`` reflects it;
* ``--refresh`` ignores the snapshot.

Only servers whose entry is missing, stale or mismatched are connected (in parallel), and only
for as long as it takes to list their tools. The tool lists still go through the full safety
screen and the approvals check on every load: a snapshot holds raw upstream definitions, never
a screened verdict, so it cannot let anything past the screen.

Secrets are never written: server configs are stored only as a hash, and the file is 0600.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Self

from quiver.catalog import ToolRecord
from quiver.config import Config, ServerConfig

log = logging.getLogger(__name__)

FORMAT = 1


def server_key(cfg: ServerConfig) -> str:
    """Hash of everything that decides which server process (or URL) answers."""
    blob = json.dumps([cfg.name, cfg.command, cfg.args, cfg.env, cfg.cwd, cfg.url, cfg.headers,
                       cfg.inherit_env], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def tools_hash(records: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(records, sort_keys=True, default=str).encode()).hexdigest()[:24]


def screen_key(config: Config) -> str:
    """What decides the screen and approvals outcome besides the definitions themselves."""
    s = config.settings
    path = s.data_dir / "approvals.json"
    try:
        approvals = hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "none"
    except OSError:
        approvals = "unreadable"
    blob = json.dumps([approvals, sorted(s.allow_flagged), s.pin_definitions], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _to_dict(r: ToolRecord) -> dict[str, Any]:
    d = asdict(r)
    d.pop("exposed_name", None)
    d.pop("expansions", None)  # attached at load time from the expansions cache
    return d


def _from_dict(d: dict[str, Any]) -> ToolRecord:
    return ToolRecord(server=d["server"], name=d["name"], description=d.get("description") or "",
                      input_schema=d.get("input_schema") or {"type": "object", "properties": {}},
                      output_schema=d.get("output_schema"), annotations=d.get("annotations"),
                      title=d.get("title"))


class Snapshot:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = {"format": FORMAT, "screen": "", "servers": {}}
        try:
            raw = json.loads(path.read_text())
            if isinstance(raw, dict) and raw.get("format") == FORMAT and isinstance(raw.get("servers"), dict):
                self.data = raw
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:  # a corrupt snapshot is only a cache miss
            log.warning("ignoring unreadable catalog snapshot %s: %s", path, e)

    def fresh(self, cfg: ServerConfig, screen: str, max_age_s: float, now: float | None = None) -> list[ToolRecord] | None:
        e = self.data["servers"].get(cfg.name)
        now = time.time() if now is None else now
        if (not e or e.get("key") != server_key(cfg) or self.data.get("screen") != screen
                or now - float(e.get("fetched", 0)) > max_age_s or e.get("hash") != tools_hash(e.get("tools", []))):
            return None
        return [_from_dict(d) for d in e["tools"]]

    def put(self, cfg: ServerConfig, records: list[ToolRecord], now: float | None = None) -> None:
        tools = [_to_dict(r) for r in records]
        self.data["servers"][cfg.name] = {"key": server_key(cfg), "fetched": time.time() if now is None else now,
                                          "hash": tools_hash(tools), "tools": tools}

    def save(self, screen: str, keep: set[str]) -> None:
        self.data["screen"] = screen
        self.data["servers"] = {k: v for k, v in self.data["servers"].items() if k in keep}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)


def snapshot_path(config: Config) -> Path:
    return config.settings.data_dir / "catalog-snapshot.json"


def write_snapshot(config: Config, pool) -> None:
    """Record what a live pool serves now (servers that are up)."""
    try:
        snap = Snapshot(snapshot_path(config))
        by_name = {c.name: c for c in config.servers if c.enabled}
        for name, up in pool.upstreams.items():
            if up.client is not None and name in by_name:
                snap.put(by_name[name], up.tools)
        snap.save(screen_key(config), set(by_name))
    except OSError as e:
        log.warning("could not write the catalog snapshot: %s", e)


class _Up:
    """Just enough of an ``Upstream`` for status output."""

    def __init__(self, cfg: ServerConfig, tools: list[ToolRecord], source: str, error: str | None = None) -> None:
        self.name, self.config, self.tools, self.source, self.error = cfg.name, cfg, tools, source, error
        self.client = object() if error is None else None
        self.state = "ready" if error is None else "down"
        self.connects = 0 if source == "snapshot" else 1


class SnapshotPool:
    """Drop-in for ``UpstreamPool`` where only the tool lists are needed (``quiver search``)."""

    def __init__(self, config: Config, max_age_s: float = 600.0, refresh: bool = False, live_factory=None) -> None:
        self.config = config
        self.max_age_s = max_age_s
        self.refresh = refresh
        self.on_change = None
        self.upstreams: dict[str, _Up] = {}
        self.connected: list[str] = []  # servers that had to be started this time
        self._live_factory = live_factory

    async def __aenter__(self) -> Self:
        cfgs = [c for c in self.config.servers if c.enabled]
        screen = screen_key(self.config)
        snap = Snapshot(snapshot_path(self.config))
        need: list[ServerConfig] = []
        for c in cfgs:
            tools = None if self.refresh else snap.fresh(c, screen, self.max_age_s)
            if tools is None:
                need.append(c)
            else:
                self.upstreams[c.name] = _Up(c, tools, "snapshot")
        if need:
            from quiver.upstream import UpstreamPool

            s = self.config.settings
            factory = self._live_factory or (lambda cs: UpstreamPool(cs, s.call_timeout_s))
            live = factory(need)
            async with live:
                for c in need:
                    up = live.upstreams.get(c.name)
                    if up is not None and up.client is not None:
                        self.upstreams[c.name] = _Up(c, list(up.tools), "live")
                        snap.put(c, up.tools)
                    else:
                        self.upstreams[c.name] = _Up(c, [], "live", (up.error if up else None) or "not started")
            self.connected = [c.name for c in need]
            try:
                snap.save(screen, {c.name for c in cfgs})
            except OSError as e:
                log.warning("could not write the catalog snapshot: %s", e)
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def restamp(self) -> None:
        """Record the current approvals/screen state as the one this snapshot was checked
        against. Called after the gateway screened these definitions; a first-use approval of
        exactly these definitions must not invalidate them on the next search."""
        snap = Snapshot(snapshot_path(self.config))
        if snap.data.get("servers"):
            try:
                snap.save(screen_key(self.config), set(snap.data["servers"]))
            except OSError as e:
                log.warning("could not write the catalog snapshot: %s", e)

    def all_tools(self) -> list[ToolRecord]:
        return [t for up in self.upstreams.values() if up.client is not None for t in up.tools]

    async def call(self, server: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": "quiver search does not call tools"}], "isError": True}

    def status(self) -> list[dict[str, Any]]:
        return [{"server": up.name, "kind": up.config.kind, "healthy": up.client is not None, "state": up.state,
                 "tools": len(up.tools), "connects": up.connects, "error": up.error, "source": up.source}
                for up in self.upstreams.values()]
