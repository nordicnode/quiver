"""End to end over real MCP: a client talks to Quiver, which talks to the demo fleet."""

import json

import pytest
from mcp import Client

from quiver.config import Config, Settings
from quiver.demo import demo_servers
from quiver.server import QuiverServer


@pytest.fixture
def config(tmp_path):
    return Config(servers=demo_servers(), settings=Settings(data_dir=tmp_path, result_budget_chars=3000))


def _text(res):
    return "".join(c.text for c in res.content if getattr(c, "type", "") == "text")


async def test_meta_tools_listed_and_loadout_grows(config):
    server = QuiverServer(config)
    async with Client(server, raise_exceptions=True) as client:
        names = [t.name for t in (await client.list_tools()).tools]
        assert set(names) == {"quiver_find_tools", "quiver_call", "quiver_result", "quiver_catalog", "quiver_pipeline"}

        res = await client.call_tool(
            "quiver_find_tools", {"task": "check which docker containers are down, read logs and restart them"}
        )
        found = json.loads(_text(res))
        loaded = found["loaded"]
        assert "docker__restart_container" in loaded
        assert all("input_schema" in t for t in found["tools"])

        names2 = [t.name for t in (await client.list_tools(cache_mode="refresh")).tools]
        assert names2[:5] == names  # meta-tools first, order stable
        assert "docker__restart_container" in names2

        # Call a loaded tool directly.
        res = await client.call_tool("docker__restart_container", {"container": "web"})
        assert json.loads(_text(res))["tool"] == "restart_container"


async def test_quiver_call_and_reduced_results(config):
    server = QuiverServer(config)
    async with Client(server, raise_exceptions=True) as client:
        res = await client.call_tool(
            "quiver_call", {"tool": "github__list_issues", "arguments": {"owner": "o", "repo": "r"}}
        )
        text = _text(res)
        assert "result reduced" in text
        handle = text.split("handle ")[1].split(".")[0]
        page = await client.call_tool("quiver_result", {"handle": handle, "grep": "Issue 77"})
        assert "Issue 77" in _text(page)


async def test_unknown_tool_suggests(config):
    server = QuiverServer(config)
    async with Client(server, raise_exceptions=True) as client:
        res = await client.call_tool("quiver_call", {"tool": "restart the web container", "arguments": {}})
        assert res.is_error
        assert "docker__restart_container" in _text(res)


async def test_catalog_overview(config):
    server = QuiverServer(config)
    async with Client(server, raise_exceptions=True) as client:
        out = json.loads(_text(await client.call_tool("quiver_catalog", {})))
        assert out["total_tools"] > 60
        assert all(s["healthy"] for s in out["status"])


async def test_self_healing_missing_args_and_wrong_name(config):
    server = QuiverServer(config)
    async with Client(server, raise_exceptions=True) as client:
        res = await client.call_tool("quiver_call", {"tool": "calendar__update_event", "arguments": {}})
        t = _text(res)
        assert res.is_error and "event_id" in t and "calendar__list_events" in t
        res = await client.call_tool("quiver_call", {"tool": "slack_send_message", "arguments": {"text": "hi"}})
        t = _text(res)
        assert "slack__slack_post_message" in t
        names = [x.name for x in (await client.list_tools(cache_mode="refresh")).tools]
        assert "slack__slack_post_message" in names


async def test_pipeline_wires_outputs(config):
    server = QuiverServer(config)
    async with Client(server, raise_exceptions=True) as client:
        res = await client.call_tool("quiver_pipeline", {"steps": [
            {"tool": "calendar__list_events", "arguments": {}},
            {"tool": "calendar__delete_event", "arguments": {"event_id": "$1.result.0.event_id"}},
        ]})
        t = _text(res)
        assert not res.is_error, t
        assert '"event_id": "ev_1"' in t or '"event_id":"ev_1"' in t
        bad = await client.call_tool("quiver_pipeline", {"steps": [
            {"tool": "calendar__delete_event", "arguments": {"event_id": "$2.x"}}]})
        assert bad.is_error


async def test_broken_upstream_does_not_take_gateway_down(tmp_path):
    from quiver.config import ServerConfig

    servers = demo_servers(["docker"]) + [ServerConfig(name="broken", command="/nonexistent/binary")]
    cfg = Config(servers=servers, settings=Settings(data_dir=tmp_path))
    async with Client(QuiverServer(cfg), raise_exceptions=True) as client:
        out = json.loads(_text(await client.call_tool("quiver_catalog", {})))
        status = {s["server"]: s for s in out["status"]}
        assert status["docker"]["healthy"] and not status["broken"]["healthy"]
        res = await client.call_tool("quiver_call", {"tool": "docker__list_containers", "arguments": {}})
        assert not res.is_error


async def test_loop_guard_nudges_repeated_identical_calls(tmp_path):
    cfg = Config(servers=demo_servers(["docker"]), settings=Settings(data_dir=tmp_path))
    async with Client(QuiverServer(cfg), raise_exceptions=True) as client:
        args = {"tool": "docker__list_containers", "arguments": {}}
        first = _text(await client.call_tool("quiver_call", args))
        second = _text(await client.call_tool("quiver_call", args))
        assert "quiver: you called" not in first
        assert "same arguments" in second
