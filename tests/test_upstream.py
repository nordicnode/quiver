"""Upstream lifecycle: real liveness, reconnect with backoff, list_changed (bug audit #8)."""

import sys
from pathlib import Path

import anyio

from quiver.config import Config, ServerConfig, Settings
from quiver.gateway import Gateway
from quiver.snapshot import Snapshot, snapshot_path
from quiver.upstream import UpstreamPool
from quiver.usage import UsageStore

SERVER = str(Path(__file__).parent / "servers" / "mutable_server.py")


def _cfg(name="m"):
    return ServerConfig(name=name, command=sys.executable, args=[SERVER])


def _pool(**kw):
    base = {"call_timeout_s": 10, "heartbeat_s": 0.2, "ping_timeout_s": 2, "backoff_base_s": 0.05, "start_timeout_s": 30}
    return UpstreamPool([_cfg()], **{**base, **kw})


async def _until(pred, timeout=15.0):
    with anyio.fail_after(timeout):
        while not pred():
            await anyio.sleep(0.05)


def _text(res):
    return res["content"][0]["text"]


async def test_a_dead_server_is_reported_down_and_reconnected():
    async with _pool() as pool:
        up = pool.upstreams["m"]
        assert pool.status()[0]["healthy"] and up.connects == 1
        assert _text(await pool.call("m", "echo", {"text": "hi"})) == "hi"
        res = await pool.call("m", "die", {})
        assert res["isError"] and "lost its connection" in _text(res)
        assert not up.healthy and pool.status()[0]["healthy"] is False  # never "healthy" while dead
        await _until(lambda: up.healthy and up.connects == 2)
        assert _text(await pool.call("m", "echo", {"text": "again"})) == "again"


async def test_heartbeat_notices_a_death_nobody_called_into():
    async with _pool() as pool:
        up = pool.upstreams["m"]
        changes = []

        async def on_change(u):
            changes.append((u.state, u.healthy))

        pool.on_change = on_change
        await pool.call("m", "die_soon", {})  # answers, then the process exits
        await _until(lambda: changes and changes[0][0] == "down")
        assert pool.status()[0]["healthy"] is False and "heartbeat" in (pool.status()[0]["error"] or "")
        await _until(lambda: up.healthy)  # and it comes back
        assert ("ready", True) in changes


async def test_unavailable_server_while_down_says_so():
    async with _pool(backoff_base_s=30) as pool:
        await pool.call("m", "die", {})
        res = await pool.call("m", "echo", {"text": "x"})
        assert res["isError"] and "reconnecting" in _text(res)
        assert pool.all_tools() == []  # a dead server's tools are not offered


async def test_supervise_false_connects_once_without_heartbeat_or_reconnect():
    async with _pool(supervise=False, heartbeat_s=0.05, backoff_base_s=0.05) as pool:
        assert pool.supervise is False
        up = pool.upstreams["m"]
        assert up.healthy and up.connects == 1
        changes = []

        async def on_change(u):
            changes.append((u.state, u.healthy))

        pool.on_change = on_change
        await pool.call("m", "die_soon", {})  # answers, then the process exits
        await anyio.sleep(0.5)  # several heartbeat intervals and reconnect delays
        assert up.connects == 1 and changes == [] and up.state == "ready"
        lost = await pool.call("m", "echo", {"text": "x"})
        assert lost["isError"] and "reconnecting" not in _text(lost)
        again = await pool.call("m", "echo", {"text": "x"})
        assert again["isError"] and "reconnecting" not in _text(again)
    assert up.client is None and up.state == "stopped"


async def test_supervise_true_still_heartbeats_and_reconnects():
    async with _pool(supervise=True, heartbeat_s=0.05, backoff_base_s=0.05) as pool:
        assert pool.supervise is True
        up = pool.upstreams["m"]
        await pool.call("m", "die_soon", {})
        await _until(lambda: up.connects == 2 and up.healthy)


async def test_gateway_supervise_false_lists_tools_status_and_writes_snapshot(tmp_path):
    cfg = Config(servers=[_cfg()], settings=Settings(data_dir=tmp_path, warm_start=0, heartbeat_s=5))
    async with Gateway(cfg, usage=UsageStore(), supervise=False) as gw:
        assert gw.pool.supervise is False
        assert {"m__echo", "m__die_soon"} <= set(gw.catalog.names())
        assert gw.pool.status()[0]["healthy"] is True
    assert Snapshot(snapshot_path(cfg)).data["servers"]["m"]["tools"]
    async with Gateway(cfg, usage=UsageStore()) as gw:
        assert gw.pool.supervise is True


async def test_list_changed_is_applied_and_rescreened_by_the_gateway(tmp_path):
    cfg = Config(servers=[_cfg()], settings=Settings(data_dir=tmp_path, warm_start=0, heartbeat_s=5))
    async with Gateway(cfg, usage=UsageStore()) as gw:
        assert {"m__echo", "m__die_soon"} <= set(gw.catalog.names())
        await _until(lambda: gw.pool.upstreams["m"].listening)
        await anyio.sleep(0.5)  # the server registers the stream just after acknowledging it
        gen = gw.generation
        await gw.call("m__mutate", {})
        await _until(lambda: gw.generation > gen)
        names = set(gw.catalog.names())
        assert "m__shout" in names and "m__die_soon" not in names  # added and removed tools
        # echo's definition changed after approval and now carries an instruction block:
        # it is held (rug pull) and also fails the screen.
        assert "m__echo" not in names
        assert "m__echo" in gw.blocked or "m__echo" in gw.held
        out = await gw.call("m__shout", {"text": "hi"})
        assert "HI" in out.result["content"][0]["text"]
