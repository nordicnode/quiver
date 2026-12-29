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


async def test_todo_github_task_caps_the_named_server_to_its_steps(tmp_path):
    # The task names GitHub, but the planner's steps are "search the codebase for TODO comments"
    # (top tool on jira) and "open a GitHub issue listing them" (top tool github__list_issues).
    # GitHub is the top choice for one step, so its cap is max(5, 1) = 5, not the whole loadout.
    for i, word in enumerate(("GitHub", "github")):
        task = f"search the codebase for TODO comments and open a {word} issue listing them"
        cfg = Config(servers=demo_servers(), settings=Settings(data_dir=tmp_path / str(i), warm_start=0, max_tools=8))
        async with Gateway(cfg, usage=UsageStore()) as gw:
            out = await gw.find(task, load=False)
        counts = Counter(t["server"] for t in out["tools"])
        names = [t["name"] for t in out["tools"]]
        assert len(names) == 8
        assert counts["github"] == 5  # max(5, 1), not lifted to 6 or 8
        assert "github__list_issues" in names  # the step GitHub is the top choice for is supplied
        assert sum(v for s, v in counts.items() if s != "github") >= 3  # the rest of the loadout is not flooded


async def test_a_named_server_keeps_the_steps_it_is_top_for(tmp_path):
    # GitHub is named and is the planner's top choice for five steps. A cap of 2 must not cut
    # those steps, and stays max(2, 5) = 5, leaving slots for the other servers.
    task = ("on GitHub: create a branch, commit a file, open a pull request, request a review, "
            "merge it and close the issue")
    tops = ["github__create_branch", "github__create_or_update_file", "github__get_pull_request_diff",
            "github__request_review", "github__merge_pull_request"]
    cfg = Config(servers=demo_servers(),
                 settings=Settings(data_dir=tmp_path, warm_start=0, max_tools=8, max_per_server=2))
    async with Gateway(cfg, usage=UsageStore()) as gw:
        out = await gw.find(task, load=False)
    counts = Counter(t["server"] for t in out["tools"])
    names = [t["name"] for t in out["tools"]]
    assert len(names) == 8
    assert counts["github"] == 5  # max(2, 5), not 2 and not all 8
    assert all(top in names for top in tops)  # every step GitHub is the top choice for is supplied
    others = [v for s, v in counts.items() if s != "github"]
    assert sum(others) == 3 and max(others) <= 2  # other servers keep their slots and stay capped
