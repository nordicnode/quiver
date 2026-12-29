"""Pinned mode: a fixed tools array, schemas in the message stream, quiver_call rewritten to
the real call for the client, and every upstream request a byte-prefix extension of the last."""

import itertools
import json
import random

from quiver.demo import demo_records
from quiver.pinned import CALL_TOOL, SEARCH_TOOL, canonical, dumps
from quiver.proxy import LoadoutProxy

TASK = "restart the crashed docker container web and tell slack channel C02 it is back"


def _anthropic_tools():
    return [{"name": r.qualified, "description": r.description, "input_schema": r.input_schema} for r in demo_records()]


def _openai_tools():
    return [{"type": "function", "function": {"name": r.qualified, "description": r.description,
                                              "parameters": r.input_schema}} for r in demo_records()]


def assert_prefix_chain(seen):
    """Every request: same tools and system bytes as the one before, messages only appended."""
    for prev, cur in itertools.pairwise(seen):
        assert dumps(cur["tools"]) == dumps(prev["tools"])
        assert dumps(cur.get("system")) == dumps(prev.get("system"))
        n = len(prev["messages"])
        assert len(cur["messages"]) > n
        assert dumps(cur["messages"][:n]) == dumps(prev["messages"])


def _anthropic_model(seen):
    """A scripted model behind the proxy, deciding from what it sees (like a real one)."""

    async def upstream(body, headers):
        seen.append(body)
        names = [t["name"] for t in body["tools"]]
        assert names[:2] == [SEARCH_TOOL, CALL_TOOL] and len(names) == 2  # nothing else, ever
        last = body["messages"][-1]
        results = [b for b in last["content"] if isinstance(b, dict) and b.get("type") == "tool_result"] \
            if isinstance(last["content"], list) else []
        n = len(seen)
        if n == 1:
            return {"content": [{"type": "text", "text": "Let me find tools."},
                                {"type": "tool_use", "id": "s1", "name": SEARCH_TOOL, "input": {"task": TASK}}],
                    "stop_reason": "tool_use"}
        if n == 2:
            found = json.loads(results[0]["content"])
            assert {"docker__restart_container", "slack__slack_post_message"} <= {t["name"] for t in found["tools"]}
            # Forgets the required argument: the proxy must answer this itself.
            return {"content": [{"type": "tool_use", "id": "c1", "name": CALL_TOOL,
                                 "input": {"name": "docker__restart_container", "arguments": {}}}],
                    "stop_reason": "tool_use"}
        if n == 3:
            assert results[0].get("is_error") and "container" in results[0]["content"]
            return {"content": [{"type": "tool_use", "id": "c2", "name": CALL_TOOL,
                                 "input": {"name": "docker__restart_container", "arguments": {"container": "web"}}}],
                    "stop_reason": "tool_use"}
        if n == 4:
            assert results[0]["tool_use_id"] == "c2"
            return {"content": [{"type": "tool_use", "id": "c3", "name": CALL_TOOL,
                                 "input": {"name": "slack__slack_post_message",
                                           "arguments": {"channel_id": "C02", "text": "web is back"}}}],
                    "stop_reason": "tool_use"}
        return {"content": [{"type": "text", "text": "Done."}], "stop_reason": "end_turn"}

    return upstream


async def test_anthropic_three_turns_are_byte_prefix_extensions():
    seen = []
    proxy = LoadoutProxy(upstream="https://reseller.example.com", transport=_anthropic_model(seen), mode="pinned")
    assert proxy.mode == "pinned"
    body = {"model": "m", "max_tokens": 256, "system": "You are an agent.", "tools": _anthropic_tools(),
            "messages": [{"role": "user", "content": TASK}]}
    out1 = await proxy.messages(body)
    calls = [b for b in out1["content"] if b["type"] == "tool_use"]
    assert [(c["name"], c["input"]) for c in calls] == [("docker__restart_container", {"container": "web"})]
    # The words written before the hidden search stay, as in a streamed answer (#29).
    assert out1["content"][0] == {"type": "text", "text": "Let me find tools."}
    assert proxy.stats["healed_calls"] == 1

    msgs = body["messages"] + [{"role": "assistant", "content": out1["content"]},
                               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c2",
                                                             "content": "restarted"}]}]
    out2 = await proxy.messages({**body, "messages": msgs})
    assert out2["content"][0]["name"] == "slack__slack_post_message"

    msgs += [{"role": "assistant", "content": out2["content"]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c3", "content": "ok"}]}]
    out3 = await proxy.messages({**body, "messages": msgs})
    assert out3["content"][0]["text"] == "Done."

    assert len(seen) == 5
    assert_prefix_chain(seen)
    # The client never saw the dispatcher or the search.
    for o in (out1, out2, out3):
        assert all(b.get("name") not in (CALL_TOOL, SEARCH_TOOL) for b in o["content"])


def _openai_model(seen):
    async def upstream(body, headers):
        seen.append(body)
        names = [t["function"]["name"] for t in body["tools"]]
        assert names == [SEARCH_TOOL, CALL_TOOL]
        n = len(seen)

        def call(cid, name, args):
            return {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": cid, "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}]}}],
                "usage": {"prompt_tokens": 100 * n, "prompt_tokens_details": {"cached_tokens": 80 * (n - 1)},
                          "completion_tokens": 5}}

        if n == 1:
            return call("s1", SEARCH_TOOL, {"task": TASK})
        if n == 2:
            assert "docker__restart_container" in body["messages"][-1]["content"]
            return call("c1", CALL_TOOL, {"name": "docker__restart_container", "arguments": {"container": "web"}})
        if n == 3:
            assert body["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "restarted"}
            # Arguments as JSON text inside the object: tolerated.
            return call("c2", CALL_TOOL, {"name": "slack__slack_post_message",
                                          "arguments": json.dumps({"channel_id": "C02", "text": "back"})})
        return {"choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "Done."}}]}

    return upstream


def _client_echo(msg):
    """What an OpenAI client sends back: re-serialised, not byte-identical to what it got."""
    out = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        out["tool_calls"] = [{"type": "function", "id": tc["id"],
                              "function": {"arguments": json.dumps(json.loads(tc["function"]["arguments"]), indent=1),
                                           "name": tc["function"]["name"]}} for tc in msg["tool_calls"]]
    return out


async def test_openai_three_turns_are_byte_prefix_extensions():
    seen = []
    proxy = LoadoutProxy(transport=_openai_model(seen))
    assert proxy.mode_for("openai") == "pinned"
    body = {"model": "m", "tools": _openai_tools(),
            "messages": [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": TASK}]}
    r1 = await proxy.chat_completions(body)
    m1 = r1["choices"][0]["message"]
    assert m1["tool_calls"][0]["function"]["name"] == "docker__restart_container"
    assert json.loads(m1["tool_calls"][0]["function"]["arguments"]) == {"container": "web"}
    msgs = body["messages"] + [_client_echo(m1), {"role": "tool", "tool_call_id": "c1", "content": "restarted"}]
    r2 = await proxy.chat_completions({**body, "messages": msgs})
    m2 = r2["choices"][0]["message"]
    assert m2["tool_calls"][0]["function"]["name"] == "slack__slack_post_message"
    assert r2["choices"][0]["finish_reason"] == "tool_calls"
    msgs += [_client_echo(m2), {"role": "tool", "tool_call_id": "c2", "content": "ok"}]
    r3 = await proxy.chat_completions({**body, "messages": msgs})
    assert r3["choices"][0]["message"]["content"] == "Done."
    assert len(seen) == 4
    assert_prefix_chain(seen)
    assert proxy.stats["ledger_hits"] == 3  # turn 2 replays one assistant message, turn 3 two
    # Usage of the hidden rounds is counted, not lost.
    assert proxy.stats["input_tokens"] == 100 + 200 + 300 + 0 and proxy.stats["cached_input_tokens"] == 240


async def test_history_without_ledger_is_rewritten_deterministically():
    """After a restart the ledger is empty: real calls in history become quiver_call, the same
    way every time, so the prompt is valid and stable from then on."""
    tools = _openai_tools()
    hist = [{"role": "user", "content": TASK},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "x1", "type": "function", "function": {
                "name": "docker__restart_container", "arguments": '{"container": "web"}'}}]},
            {"role": "tool", "tool_call_id": "x1", "content": "restarted"}]
    seen = []

    async def upstream(body, headers):
        seen.append(body)
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}

    for _ in range(2):
        await LoadoutProxy(transport=upstream).chat_completions({"tools": tools, "messages": hist})
    assert dumps(seen[0]) == dumps(seen[1])
    fn = seen[0]["messages"][1]["tool_calls"][0]["function"]
    assert fn["name"] == CALL_TOOL
    assert json.loads(fn["arguments"]) == {"name": "docker__restart_container", "arguments": {"container": "web"}}


async def test_unknown_tool_and_mixed_turn():
    seen = []

    async def upstream(body, headers):
        seen.append(body)
        if len(seen) == 1:
            return {"content": [{"type": "tool_use", "id": "a", "name": CALL_TOOL,
                                 "input": {"name": "docker_restart", "arguments": {"container": "web"}}}]}
        assert "docker__restart_container" in body["messages"][-1]["content"][0]["content"]
        # A search and a real call in one turn: the real call goes out, the search is dropped.
        return {"content": [{"type": "tool_use", "id": "b", "name": SEARCH_TOOL, "input": {"task": "slack"}},
                            {"type": "tool_use", "id": "c", "name": CALL_TOOL,
                             "input": {"name": "docker__restart_container", "arguments": {"container": "web"}}}],
                "stop_reason": "tool_use"}

    proxy = LoadoutProxy(mode="pinned", transport=upstream)
    out = await proxy.messages({"tools": _anthropic_tools(), "messages": [{"role": "user", "content": TASK}]})
    assert [(b["id"], b["name"]) for b in out["content"]] == [("c", "docker__restart_container")]
    turn = proxy.ledger.turns()[0]
    assert [b["name"] for b in turn.assistant["content"]] == [CALL_TOOL]  # upstream record matches


def test_canonical_tools_across_sessions():
    """Same catalog in another order (tools and keys) gives the same bytes."""
    tools = _anthropic_tools()
    shuffled = [dict(reversed(list(t.items()))) for t in tools]
    random.Random(4).shuffle(shuffled)
    core = ["slack__slack_post_message", "github__list_issues"]
    for mode in ("pinned", "native"):
        p = LoadoutProxy(mode=mode, core=core, cache_breakpoints=False)
        a = p.rewrite({"tools": tools, "messages": []}) if mode == "native" else \
            p.rewrite_inline({"tools": tools, "messages": []})[0]
        b = p.rewrite({"tools": shuffled, "messages": []}) if mode == "native" else \
            p.rewrite_inline({"tools": shuffled, "messages": []})[0]
        assert dumps(a["tools"]) == dumps(b["tools"])
    from quiver.pinned import AnthropicShape

    shape = AnthropicShape()
    p = LoadoutProxy(mode="pinned", core=core)
    t1, _ = p.pinned_tools(shape, shape.tools({"tools": tools}))
    t2, _ = p.pinned_tools(shape, shape.tools({"tools": shuffled}))
    assert json.dumps(t1) == json.dumps(t2)  # even without sort_keys: the objects are canonical
    assert [t["name"] for t in t1] == [SEARCH_TOOL, CALL_TOOL, "github__list_issues", "slack__slack_post_message"]
    assert canonical({"b": 1, "a": {"d": 1, "c": 2}}) == {"a": {"c": 2, "d": 1}, "b": 1}


def test_auto_mode_choice():
    # No host is special: until an upstream has been tried, auto mode does not know.
    for url in ("https://api.anthropic.com", "https://models.example.com/anthropic"):
        assert LoadoutProxy(upstream=url).mode == "auto"
        assert LoadoutProxy(upstream=url).mode_for("openai") == "pinned"
    assert LoadoutProxy(mode="inline").mode == "inline"


async def test_non_streamed_and_streamed_pinned_answers_carry_the_same_words():
    """#29: text written before a hidden search reaches the client with or without streaming,
    and the next turn still replays the hidden search from the ledger (prefix kept)."""
    for stream in (False, True):
        seen = []

        async def upstream(body, headers, seen=seen):
            seen.append(body)
            if len(seen) == 1:
                return {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": "Looking for tools. ",
                    "tool_calls": [{"id": "s1", "type": "function", "function": {
                        "name": SEARCH_TOOL, "arguments": json.dumps({"task": TASK})}}]}}]}
            return {"choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "All done."}}]}

        proxy = LoadoutProxy(openai_upstream="https://up.example/v1", transport=upstream)
        body = {"model": "m", "tools": _openai_tools(), "messages": [{"role": "user", "content": TASK}]}
        if stream:
            chunks = [c async for c in proxy.stream_chat_completions({**body, "stream": True})]
            text = "".join(json.loads(c[6:])["choices"][0]["delta"].get("content") or ""
                           for c in chunks if c.startswith("data: {") and json.loads(c[6:]).get("choices"))
        else:
            text = (await proxy.chat_completions(body))["choices"][0]["message"]["content"]
        assert text == "Looking for tools. All done.", (stream, text)
        nxt = {**body, "messages": body["messages"] + [{"role": "assistant", "content": text},
                                                        {"role": "user", "content": "thanks"}]}
        await proxy.chat_completions(nxt)
        assert proxy.stats["ledger_hits"] == 1
        assert_prefix_chain(seen[1:])


def test_ledger_is_bounded_by_size_as_well_as_entries():
    from quiver.pinned import Ledger, Turn

    big = [{"role": "user", "content": "x" * 10_000}]
    ledger = Ledger(capacity=1000, max_bytes=50_000)
    for i in range(20):
        ledger.put(f"k{i}", Turn(big, {"role": "assistant", "content": "ok"}))
    assert len(ledger) == 4 and ledger.bytes <= 50_000
    assert ledger.get("k19") is not None and ledger.get("k0") is None  # the oldest went first
    ledger.put("k19", Turn([], {"role": "assistant", "content": "ok"}))  # replacing frees its size
    assert ledger.bytes < 40_000


def test_validate_survives_unresolvable_ref():
    """#6: a $ref that points nowhere made validate() raise, so every quiver_call of that tool
    failed the whole request with a 502. Such a schema is unusable: the call goes through."""
    from quiver.pinned import validate

    schema = {"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}, "required": ["a"]}
    assert validate(schema, {"a": 1}) == []
    assert validate(schema, {}) == ["'a' is a required property"]  # what does not touch the $ref still counts


def test_validate_never_fetches_a_remote_ref(monkeypatch):
    import urllib.request

    from quiver.pinned import validate

    def no_network(*a, **k):
        raise AssertionError("validate() tried to fetch a remote $ref")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    schema = {"type": "object", "properties": {"a": {"$ref": "https://schemas.example/a.json"}}}
    assert validate(schema, {"a": 1}) == []
    assert validate({"type": "object", "required": ["b"]}, {}) == ["'b' is a required property"]
