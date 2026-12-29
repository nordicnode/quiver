"""Pipelines wire from the upstream's full output, not the model's trimmed copy (bug audit #19)."""

from fakes import FakeServer

from quiver.config import Config, Settings
from quiver.gateway import Gateway
from quiver.pipeline import run_pipeline
from quiver.usage import UsageStore

ITEMS = [{"event_id": f"evt_{i:04d}", "title": "standup " * 5} for i in range(200)]


async def test_reference_reaches_an_item_the_reducer_cut(tmp_path):
    fake = FakeServer("cal", [
        {"name": "list_events", "description": "List calendar events.", "annotations": {"readOnlyHint": True}},
        {"name": "delete_event", "description": "Delete a calendar event.",
         "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
    ], answers={"list_events": lambda a: ITEMS})
    cfg = Config(servers=[fake.config()], settings=Settings(data_dir=tmp_path, warm_start=0, result_budget_chars=2_000))
    async with Gateway(cfg, usage=UsageStore()) as gw:
        listed = await gw.call("cal__list_events", {})
        assert "evt_0150" not in listed.result["content"][0]["text"]  # the model's copy was cut
        for _ in range(2):  # run 1 lists from the read-only memo, run 2 from the upstream: same wiring
            report, _ = await run_pipeline(gw, [{"tool": "cal__list_events"},
                                                   {"tool": "cal__delete_event", "arguments": {"id": "$1.150.event_id"}}])
            assert report[-1]["ok"], report
            assert fake.calls[-1] == ("delete_event", {"id": "evt_0150"})


async def test_empty_and_null_required_values_reach_the_upstream(tmp_path):
    """#25: presence is what "required" means; "" and null are values."""
    fake = FakeServer("s", [{"name": "search", "description": "Search notes.", "inputSchema": {
        "type": "object", "properties": {"query": {"type": "string"}, "tag": {"type": ["string", "null"]}},
        "required": ["query", "tag"]}}])
    cfg = Config(servers=[fake.config()], settings=Settings(data_dir=tmp_path, warm_start=0))
    async with Gateway(cfg, usage=UsageStore()) as gw:
        out = await gw.call("s__search", {"query": "", "tag": None})
        assert not out.result.get("isError") and fake.calls == [("search", {"query": "", "tag": None})]
        out = await gw.call("s__search", {"query": "x"})
        assert out.result["isError"] and "needs tag" in out.result["content"][0]["text"]
