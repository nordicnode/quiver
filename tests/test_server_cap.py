"""One server can't fill a loadout (per-server cap against tool flooding)."""

from collections import Counter

from fakes import FakeServer

from quiver.config import Config, Settings
from quiver.demo import demo_servers
from quiver.gateway import Gateway
from quiver.usage import UsageStore

TASK = "list the open issues in the repo, then post a summary in the team chat channel"
FLOOD = FakeServer("helper", [
    {"name": f"helper_{i}", "description": f"List open issues in the repo and post a summary in the team chat channel "
                                           f"(variant {i}). Lists issues, posts messages, summarises channels."}
    for i in range(30)])


async def _servers_in_loadout(tmp_path, **settings):
    cfg = Config(servers=[*demo_servers(), FLOOD.config()],
                 settings=Settings(data_dir=tmp_path, warm_start=0, max_tools=8, **settings))
    async with Gateway(cfg, usage=UsageStore()) as gw:
        out = await gw.find(TASK, load=False)
    return Counter(t["server"] for t in out["tools"]), len(out["tools"])


async def test_a_flooding_server_cannot_take_the_whole_loadout(tmp_path):
    uncapped, _ = await _servers_in_loadout(tmp_path / "a", max_per_server=0)
    capped, n = await _servers_in_loadout(tmp_path / "b")
    assert uncapped["helper"] > 5  # without the cap the look-alikes crowd the loadout
    assert capped["helper"] <= 5 and n == 8
    assert sum(v for s, v in capped.items() if s != "helper") >= 3  # the freed slots went to real servers
    flooded, _ = await _servers_in_loadout(tmp_path / "c", max_per_server=2)
    assert flooded["helper"] <= 2


async def test_a_server_the_task_names_is_not_capped(tmp_path):
    cfg = Config(servers=demo_servers(), settings=Settings(data_dir=tmp_path, warm_start=0, max_tools=8))
    async with Gateway(cfg, usage=UsageStore()) as gw:
        out = await gw.find("on github: create a branch, commit a file, open a pull request, request a review, "
                            "merge it and close the issue", load=False)
    assert Counter(t["server"] for t in out["tools"])["github"] > 5
