"""Settings that must reach the code that uses them (bug audit #11, #21)."""

import json

from quiver.config import Config, Settings
from quiver.demo import demo_servers
from quiver.gateway import Gateway
from quiver.server import QuiverServer
from quiver.usage import UsageStore

TASK = ("list my calendar events then post a summary to slack and open a github issue "
        "and restart the container")


async def test_find_tools_uses_configured_max_tools(tmp_path):
    cfg = Config(servers=demo_servers(), settings=Settings(max_tools=3, data_dir=tmp_path, warm_start=0))
    gw = Gateway(cfg, usage=UsageStore())
    srv = QuiverServer(cfg, gw)
    async with gw:
        res = await srv.call_tool("quiver_find_tools", {"task": TASK})  # no max_tools, as a model would call it
        blocks = res[0] if isinstance(res, tuple) else res
        text = next(getattr(b, "text", None) or b.get("text") for b in getattr(blocks, "content", blocks))
        assert len(json.loads(text)["tools"]) == 3
        res = await srv.call_tool("quiver_find_tools", {"task": TASK, "max_tools": 5})  # an explicit value wins
        blocks = res[0] if isinstance(res, tuple) else res
        text = next(getattr(b, "text", None) or b.get("text") for b in getattr(blocks, "content", blocks))
        assert len(json.loads(text)["tools"]) == 5


def test_cli_search_defaults_to_the_setting():
    from quiver import cli

    seen = {}

    def fake(args):
        seen["k"] = args.k

    orig = cli.cmd_search
    cli.cmd_search = fake
    try:
        cli.main(["search", "anything"])
    except SystemExit:
        pass
    finally:
        cli.cmd_search = orig
    assert seen.get("k") is None, seen
