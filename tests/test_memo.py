"""Identical read-only calls inside one session are answered from memory, never write calls."""

from contextlib import asynccontextmanager

from quiver.catalog import ToolRecord
from quiver.config import Config, Settings
from quiver.demo import demo_servers
from quiver.gateway import Gateway
from quiver.signals import is_read_only


@asynccontextmanager
async def gateway(tmp_path):
    cfg = Config(servers=demo_servers(["github", "docker"]), settings=Settings(data_dir=tmp_path, warm_start=0))
    async with Gateway(cfg) as g:
        calls = []
        real = g.pool.call

        async def counting(server, tool, args):
            calls.append(tool)
            return await real(server, tool, args)

        g.pool.call = counting
        now = [1000.0]
        g.clock = lambda: now[0]
        g.upstream_calls, g.now = calls, now
        yield g


def _text(outcome):
    return " ".join(c.get("text", "") for c in outcome.result["content"])


async def test_repeat_read_is_memoised(tmp_path):
    async with gateway(tmp_path) as gw:
        a = await gw.call("github__list_issues", {"owner": "o", "repo": "r"})
        gw.now[0] += 30
        b = await gw.call("github__list_issues", {"repo": "r", "owner": "o"})  # same arguments, other order
        assert gw.upstream_calls == ["list_issues"]
        assert "same call 30s ago" in _text(b) and "same call" not in _text(a)
        # Other arguments, another session, or past the TTL: a real call.
        await gw.call("github__list_issues", {"owner": "o", "repo": "other"})
        await gw.call("github__list_issues", {"owner": "o", "repo": "r"}, session="s2")
        gw.now[0] += 61
        await gw.call("github__list_issues", {"owner": "o", "repo": "r"})
        assert len(gw.upstream_calls) == 4


async def test_writes_never_memoised_and_clear_reads(tmp_path):
    async with gateway(tmp_path) as gw:
        for _ in range(2):
            await gw.call("docker__restart_container", {"container": "web"})
        assert gw.upstream_calls == ["restart_container", "restart_container"]
        await gw.call("docker__list_containers", {})
        await gw.call("github__create_issue", {"owner": "o", "repo": "r", "title": "t"})  # a write in between
        await gw.call("docker__list_containers", {})
        assert gw.upstream_calls.count("list_containers") == 2


async def test_memo_off(tmp_path):
    cfg = Config(servers=demo_servers(["docker"]), settings=Settings(data_dir=tmp_path, memo_ttl_s=0, warm_start=0))
    async with Gateway(cfg) as g:
        await g.call("docker__list_containers", {})
        out = await g.call("docker__list_containers", {})
        assert "same call" not in _text(out) and g.memo_stats["hits"] == 0


def test_read_only_detection():
    assert is_read_only(ToolRecord("s", "list_things"))
    assert not is_read_only(ToolRecord("s", "delete_thing"))
    # Annotations win over the name, both ways.
    assert not is_read_only(ToolRecord("s", "query", annotations={"readOnlyHint": False}))
    assert is_read_only(ToolRecord("s", "ping", annotations={"readOnlyHint": True}))
    assert not is_read_only(ToolRecord("s", "get_and_reset", annotations={"destructiveHint": True}))
