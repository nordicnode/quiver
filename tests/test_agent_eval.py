"""The agent benchmark runs offline end to end: a stub model behind a simulated prefix cache."""

import importlib.util
import json
from pathlib import Path

import pytest

from quiver.retrieval.hybrid import HybridRetriever

TASK = "restart the crashed docker container web and post in slack channel C02 that it is back"
NEED = ["docker__restart_container", "slack__slack_post_message"]


@pytest.fixture(scope="module")
def ev():
    path = Path(__file__).resolve().parents[1] / "scripts/agent_eval.py"
    spec = importlib.util.spec_from_file_location("agent_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StubModel:
    """Calls the needed tools one by one, the way the condition's tools allow; reports usage
    with a prefix cache like a provider's: tools are rendered first, then the messages."""

    def __init__(self):
        self.last = ""

    def __call__(self, messages, tools):
        rendered = json.dumps(tools, sort_keys=True) + "".join(json.dumps(m, sort_keys=True) for m in messages)
        common = 0
        for a, b in zip(rendered, self.last, strict=False):
            if a != b:
                break
            common += 1
        self.last = rendered
        usage = {"prompt_tokens": len(rendered) // 4, "prompt_tokens_details": {"cached_tokens": common // 4},
                 "completion_tokens": 10}
        names = {t["function"]["name"] for t in tools}
        n = sum(1 for m in messages if m["role"] == "tool")
        if "quiver_search_tools" in names and n == 0:
            return self._call("quiver_search_tools", {"task": TASK}, usage)
        if "quiver_find_tools" in names and n == 0:
            return self._call("quiver_find_tools", {"task": TASK}, usage)
        step = n - (1 if names & {"quiver_search_tools", "quiver_find_tools"} else 0)
        if step >= len(NEED):
            return {"choices": [{"message": {"role": "assistant", "content": "All done."}}], "usage": usage}
        tool = NEED[step]
        args = {"container": "web"} if "docker" in tool else {"channel_id": "C02", "text": "web is back"}
        if "quiver_call" in names:
            return self._call("quiver_call", {"name": tool, "arguments": args}, usage)
        assert tool in names
        return self._call(tool, args, usage)

    @staticmethod
    def _call(name, args, usage):
        return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{abs(hash((name, json.dumps(args)))) % 10**6}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]}}], "usage": usage}


def test_pinned_condition_end_to_end(ev):
    world = ev.World(HybridRetriever(), HybridRetriever)
    rows = {}
    for cond in ("all", "quiver", "pinned"):
        res = ev.run_task(world, cond, TASK, chat_fn=StubModel())
        rows[cond] = res
        assert all(ev.step_done(n, res["called"]) for n in NEED), (cond, res)
        assert res["uncached_tokens"] == res["input_tokens"] - res["cached_tokens"]
    pinned = rows["pinned"]
    # The client sees plain calls of the real tools; the proxy's hidden rounds are counted.
    assert pinned["called"] == NEED and pinned["wrong"] == 0
    assert pinned["cached_tokens"] > 0
    # A fixed tools array keeps the cache: a larger share is served from it than when tools
    # are appended to the list mid-conversation, and far less is billed than sending everything.
    print({c: (r["input_tokens"], r["cached_tokens"], r["uncached_tokens"]) for c, r in rows.items()})
    share = {c: r["cached_tokens"] / r["input_tokens"] for c, r in rows.items()}
    assert share["pinned"] > share["quiver"]
    assert pinned["uncached_tokens"] < rows["all"]["uncached_tokens"]
