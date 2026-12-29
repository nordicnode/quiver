"""The model proxy with a scripted upstream: the model searches, then calls a real tool."""

import asyncio
import hashlib
import json
import time

from quiver.demo import demo_records
from quiver.proxy import SEARCH_TOOL, CachingEmbedder, LoadoutProxy, ToolIndex, sse_from_message
from quiver.retrieval.dense import DenseIndex
from quiver.retrieval.hybrid import HybridRetriever


def _client_tools():
    return [{"name": r.qualified, "description": r.description, "input_schema": r.input_schema} for r in demo_records()]


async def test_proxy_answers_search_and_returns_real_call():
    seen = []

    async def upstream(body, headers):
        seen.append(body)
        if len(seen) == 1:
            names = [t["name"] for t in body["tools"]]
            assert names[0] == SEARCH_TOOL
            assert all(t.get("defer_loading") for t in body["tools"][1:])
            return {"type": "message", "role": "assistant", "stop_reason": "tool_use", "content": [
                {"type": "tool_use", "id": "t1", "name": SEARCH_TOOL,
                 "input": {"task": "restart the crashed docker container and tell slack"}}]}
        # Second round: the search result must be tool_reference blocks.
        result = body["messages"][-1]["content"][0]
        assert result["type"] == "tool_result"
        loaded = [c["tool_name"] for c in result["content"]]
        assert "docker__restart_container" in loaded and "slack__slack_post_message" in loaded
        return {"type": "message", "role": "assistant", "stop_reason": "tool_use", "content": [
            {"type": "tool_use", "id": "t2", "name": "docker__restart_container", "input": {"container": "web"}}]}

    proxy = LoadoutProxy(transport=upstream)
    body = {"model": "some-model", "max_tokens": 512, "tools": _client_tools(),
            "messages": [{"role": "user", "content": "restart the crashed docker container and tell slack"}]}
    out = await proxy.messages(body)
    assert out["content"][0]["name"] == "docker__restart_container"
    assert proxy.stats["searches"] == 1
    # The client's own request was not mutated.
    assert "defer_loading" not in body["tools"][0]


async def test_small_tool_lists_pass_through():
    async def upstream(body, headers):
        assert all(t["name"] != SEARCH_TOOL for t in body["tools"])
        return {"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"}

    proxy = LoadoutProxy(transport=upstream)
    out = await proxy.messages({"tools": _client_tools()[:3], "messages": [{"role": "user", "content": "x"}]})
    assert out["content"][0]["text"] == "hi"


def test_sse_shape():
    events = "".join(sse_from_message({"id": "m", "type": "message", "role": "assistant", "stop_reason": "tool_use",
                                       "content": [{"type": "tool_use", "id": "a", "name": "x", "input": {"q": 1}}],
                                       "usage": {"output_tokens": 3}}))
    assert events.startswith("event: message_start")
    assert "input_json_delta" in events and events.rstrip().endswith('{"type": "message_stop"}')


async def test_inline_mode_loads_into_tool_list():
    seen = []

    async def upstream(body, headers):
        seen.append(body)
        names = [t["name"] for t in body["tools"]]
        if len(seen) == 1:
            assert names == [SEARCH_TOOL]  # nothing loaded yet: one small tool
            return {"content": [{"type": "tool_use", "id": "s1", "name": SEARCH_TOOL,
                                 "input": {"task": "restart the crashed docker container and tell slack"}}],
                    "stop_reason": "tool_use"}
        assert "docker__restart_container" in names and names[0] == SEARCH_TOOL
        assert "Loaded:" in body["messages"][-1]["content"][0]["content"]
        return {"content": [{"type": "tool_use", "id": "c1", "name": "docker__restart_container",
                             "input": {"container": "web"}}], "stop_reason": "tool_use"}

    assert LoadoutProxy(upstream="https://apihub.example.com/v1").mode == "auto"  # not tried yet
    proxy = LoadoutProxy(upstream="https://apihub.example.com/v1", transport=upstream, mode="inline")
    assert proxy.mode == "inline"
    body = {"tools": _client_tools(), "messages": [{"role": "user", "content": "restart web and tell slack"}]}
    out = await proxy.messages(body)
    assert out["content"][0]["name"] == "docker__restart_container"
    # The next client turn keeps the loaded tools without searching again.
    body2 = {**body, "messages": body["messages"] + [{"role": "assistant", "content": out["content"]}]}
    seen.clear()

    async def upstream2(b, h):
        assert "docker__restart_container" in [t["name"] for t in b["tools"]]
        return {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}

    proxy.transport = upstream2
    assert (await proxy.messages(body2))["content"][0]["text"] == "done"


def test_inline_prefix_is_cache_stable():
    """Loading tools must never change what comes before them in the prompt: the search
    tool and the tools already present stay byte-identical, new tools only append."""
    import json

    from quiver.proxy import LoadoutProxy

    tools = [{"name": f"t{i}", "description": f"tool {i}", "input_schema": {"type": "object"}} for i in range(40)]
    proxy = LoadoutProxy(upstream="http://upstream.invalid", mode="inline")
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": tools}
    first, state = proxy.rewrite_inline(body)
    state.loaded.extend(["t5", "t9"])  # what a search in this turn loaded
    answer = {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}
    proxy._remember_inline(state, answer)
    second, _ = proxy.rewrite_inline({**body, "messages": body["messages"] + [answer,
                                                                             {"role": "user", "content": "more"}]})
    a, b = first["tools"], second["tools"]
    assert json.dumps(a, sort_keys=True) == json.dumps(b[: len(a)], sort_keys=True)
    assert [t["name"] for t in b[len(a):]] == ["t5", "t9"]


def _marks(body):
    out = []
    for t in body["tools"]:
        if "cache_control" in t:
            out.append(("tool", t["name"]))
    for m in body["messages"]:
        for b in m["content"] if isinstance(m["content"], list) else []:
            if "cache_control" in b:
                out.append(("msg", b.get("text") or b.get("type")))
    return out


def test_native_breakpoints_on_last_prompt_tool_and_latest_message():
    proxy = LoadoutProxy(upstream="https://api.anthropic.com", core=["slack__slack_post_message"])
    body = {"tools": _client_tools(), "messages": [{"role": "user", "content": "first"},
                                                    {"role": "assistant", "content": "ok"},
                                                    {"role": "user", "content": "restart web"}]}
    out = proxy.rewrite(body)
    # The last tool that stays in the prompt (deferred tools can't carry cache_control).
    assert _marks(out) == [("tool", "slack__slack_post_message"), ("msg", "restart web")]
    kept = [t for t in out["tools"] if not t.get("defer_loading")]
    assert [t["name"] for t in kept] == [SEARCH_TOOL, "slack__slack_post_message"]
    assert "cache_control" not in str(body)  # the client's request is untouched


def test_breakpoints_respect_client_marks_and_limit():
    proxy = LoadoutProxy(upstream="https://api.anthropic.com")
    eph = {"type": "ephemeral"}
    # The client already marked three blocks, including the latest one: we add only the tool mark.
    msgs = [{"role": "user", "content": [{"type": "text", "text": f"m{i}", "cache_control": eph}]} for i in range(3)]
    out = proxy.rewrite({"tools": _client_tools(), "messages": msgs})
    assert sum(1 for k, _ in _marks(out) if k == "tool") == 1 and len(_marks(out)) == 4
    # Four client marks: nothing added.
    msgs4 = msgs + [{"role": "user", "content": [{"type": "text", "text": "m3", "cache_control": eph}]}]
    out = proxy.rewrite({"tools": _client_tools(), "messages": msgs4})
    assert len(_marks(out)) == 4 and not any(k == "tool" for k, _ in _marks(out))
    # Configurable off.
    off = LoadoutProxy(upstream="https://api.anthropic.com", cache_breakpoints=False)
    assert _marks(off.rewrite({"tools": _client_tools(), "messages": [{"role": "user", "content": "x"}]})) == []


# ---------------------------------------------------------------- search off the event loop (#13)

class SlowRetriever(HybridRetriever):
    """BM25, with an index build that blocks its thread like a CPU-bound embedding pass."""

    builds = 0

    def build(self, records):
        SlowRetriever.builds += 1
        time.sleep(0.3)
        super().build(records)


async def test_search_does_not_block_the_event_loop():
    async def upstream(body, headers):
        if len(body["messages"]) == 1:
            return {"role": "assistant", "stop_reason": "tool_use", "content": [
                {"type": "tool_use", "id": "t1", "name": SEARCH_TOOL, "input": {"task": "restart the docker container"}}]}
        return {"role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}]}

    proxy = LoadoutProxy(transport=upstream, retriever_factory=SlowRetriever, mode="native")
    body = {"model": "m", "max_tokens": 9, "tools": _client_tools(),
            "messages": [{"role": "user", "content": "restart the docker container"}]}
    ticks = 0
    done = asyncio.Event()

    async def other_stream():  # another client's stream, which must keep moving meanwhile
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    t = asyncio.create_task(other_stream())
    start = time.monotonic()
    await proxy.messages(body)
    done.set()
    await t
    assert time.monotonic() - start >= 0.3
    assert ticks >= 10, ticks  # ~30 when the build runs off the loop; 1-2 when it blocks it


async def test_concurrent_searches_build_one_index_per_tool_list():
    SlowRetriever.builds = 0
    index = ToolIndex(SlowRetriever)
    tools = _client_tools()
    a, b = await asyncio.gather(index.asearch(tools, "restart the docker container", 5),
                                index.asearch(tools, "post a slack message", 5))
    assert SlowRetriever.builds == 1 and index.builds == 1
    assert "docker__restart_container" in a and any(n.startswith("slack__") for n in b)


def test_index_cache_is_keyed_by_content_and_evicts_least_recently_used():
    index = ToolIndex(HybridRetriever, max_cached=2)
    tools = _client_tools()
    index.search(tools, "restart docker", 3)
    # Same names and descriptions, different schema: a different index, not the stale one.
    changed = [dict(t, input_schema={"type": "object", "properties": {"renamed": {"type": "string"}}})
               if t["name"] == "docker__restart_container" else t for t in tools]
    planner, _ = index.planner_for(changed)
    assert index.builds == 2
    assert "renamed" in planner.catalog.get("docker__restart_container").input_schema["properties"]
    index.search(tools, "restart docker", 3)  # the first list again: still cached, now most recent
    index.search(tools[:-1], "restart docker", 3)  # a third list evicts the least recent (changed)
    assert index.builds == 3
    index.search(tools, "restart docker", 3)
    assert index.builds == 3
    index.planner_for(changed)
    assert index.builds == 4


class CountingEmbedder:
    name = "fake"

    def __init__(self):
        self.docs = 0
        self.queries = 0

    def _vec(self, text):
        h = hashlib.sha256(text.encode()).digest()
        return [b / 255 for b in h[:16]]

    def embed_documents(self, texts):
        self.docs += len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        self.queries += 1
        return self._vec("q" + text)


def test_vectors_are_reused_across_tool_lists():
    inner = CountingEmbedder()
    emb = CachingEmbedder(inner)
    index = ToolIndex(lambda: HybridRetriever(DenseIndex(emb)))
    tools = _client_tools()
    index.search(tools, "restart the docker container", 5)
    assert inner.docs == len(tools)
    extra = {"name": "notes__add_note", "description": "Add a note", "input_schema": {"type": "object"}}
    index.search(tools + [extra], "restart the docker container", 5)  # a new list, one new tool
    assert inner.docs == len(tools) + 1
    index.search(list(reversed(tools)), "add a note", 5)  # reordered: a new index, no new vectors
    assert inner.docs == len(tools) + 1


def test_vector_cache_keys_on_embedded_text_not_tool_fingerprint(tmp_path, monkeypatch):
    import sys
    import types

    from quiver.catalog import ToolRecord

    np = types.ModuleType("numpy")
    np.asarray = lambda values, dtype=None: list(values)
    monkeypatch.setitem(sys.modules, "numpy", np)  # exercise multi-vector example caching without numpy
    path = tmp_path / "vectors.json"
    a = ToolRecord(server="slack", name="post_message", description="Post a message.", input_schema={},
                   expansions=["announce it in the team channel"])
    b = ToolRecord(server="slack", name="post_message", description="Post a message.", input_schema={},
                   expansions=["send a note to the channel"])
    assert a.fingerprint() == b.fingerprint()

    first = CountingEmbedder()
    DenseIndex(first, path, multi=True).build([a])
    assert first.docs == 1 and first.queries == 1
    second = CountingEmbedder()
    DenseIndex(second, path, multi=True).build([b])
    # Same tool fingerprint, different embedded text: b must not reuse a's document vector.
    assert second.docs == 1 and second.queries == 1
    cache = json.loads(path.read_text())
    assert len(cache) == 4
    assert len({tuple(v) for v in cache.values()}) == 4

    # Both tools' document and example vectors coexist and are reused.
    third = CountingEmbedder()
    DenseIndex(third, path, multi=True).build([a, b])
    assert third.docs == 0 and third.queries == 0


# ---------------------------------------------------------------- words before a hidden search (#29)

async def test_native_and_inline_non_streamed_answers_keep_words_written_before_a_search():
    for mode in ("native", "inline"):
        seen = []

        async def upstream(body, headers, seen=seen):
            seen.append(body)
            if len(seen) == 1:
                return {"role": "assistant", "stop_reason": "tool_use", "content": [
                    {"type": "text", "text": "Let me look."},
                    {"type": "tool_use", "id": "t1", "name": SEARCH_TOOL, "input": {"task": "restart docker web"}}]}
            return {"role": "assistant", "stop_reason": "tool_use", "content": [
                {"type": "tool_use", "id": "t2", "name": "docker__restart_container", "input": {"container": "web"}}]}

        out = await LoadoutProxy(transport=upstream, mode=mode).messages(
            {"model": "m", "max_tokens": 9, "tools": _client_tools(),
             "messages": [{"role": "user", "content": "restart docker web"}]})
        assert [b["type"] for b in out["content"]] == ["text", "tool_use"], mode
        assert out["content"][0]["text"] == "Let me look." and out["content"][1]["name"] == "docker__restart_container"


# ---------------------------------------------------------------- out of search rounds (#22)

async def test_native_and_inline_out_of_rounds_end_in_words_not_a_search_call():
    from quiver.proxy import MAX_SEARCH_ROUNDS, NO_TOOLS

    for mode in ("native", "inline"):
        seen = []

        async def upstream(body, headers, seen=seen):  # a model that never stops searching
            seen.append(body)
            return {"role": "assistant", "stop_reason": "tool_use", "content": [
                {"type": "tool_use", "id": f"s{len(seen)}", "name": SEARCH_TOOL, "input": {"task": "find a tool"}}]}

        out = await LoadoutProxy(transport=upstream, mode=mode).messages(
            {"model": "m", "max_tokens": 9, "tools": _client_tools(), "messages": [{"role": "user", "content": "x"}]})
        assert out["stop_reason"] == "end_turn", mode
        assert out["content"] == [{"type": "text", "text": NO_TOOLS}], mode
        assert len(seen) == MAX_SEARCH_ROUNDS + 1


# ---------------------------------------------------------------- inline state per conversation (#24)

async def test_inline_conversations_that_open_alike_do_not_share_loaded_tools():
    async def upstream(body, headers):
        last = body["messages"][-1]
        if len(body["messages"]) == 1:
            return {"content": [{"type": "tool_use", "id": "s1", "name": SEARCH_TOOL,
                                 "input": {"task": "restart the crashed docker container"}}], "stop_reason": "tool_use"}
        if isinstance(last["content"], list) and last["content"][0].get("type") == "tool_result":
            return {"content": [{"type": "text", "text": "restarted"}], "stop_reason": "end_turn"}
        return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}

    proxy = LoadoutProxy(transport=upstream, mode="inline")
    opening = [{"role": "user", "content": "hello"}]
    body = {"system": "You are an agent.", "tools": _client_tools(), "messages": opening}
    out = await proxy.messages(body)  # conversation A loads docker tools
    a_next = {**body, "messages": opening + [{"role": "assistant", "content": out["content"]},
                                              {"role": "user", "content": "next"}]}
    work_a, _ = proxy.rewrite_inline(a_next)
    assert "docker__restart_container" in [t["name"] for t in work_a["tools"]]
    # Conversation B opens with the same system prompt and first message but went elsewhere.
    b = {**body, "messages": opening + [{"role": "assistant", "content": [{"type": "text", "text": "Hi!"}]},
                                        {"role": "user", "content": "next"}]}
    work_b, _ = proxy.rewrite_inline(b)
    assert [t["name"] for t in work_b["tools"]] == [SEARCH_TOOL]


def test_inline_state_is_bounded():
    proxy = LoadoutProxy(mode="inline", ledger_size=3)
    tools = [{"name": f"t{i}", "description": f"tool {i}", "input_schema": {"type": "object"}} for i in range(20)]
    for i in range(10):
        _, state = proxy.rewrite_inline({"tools": tools, "messages": [{"role": "user", "content": f"c{i}"}]})
        state.loaded.append("t1")
        proxy._remember_inline(state, {"role": "assistant", "content": [{"type": "text", "text": "x"}]})
    assert len(proxy._loaded) == 3
