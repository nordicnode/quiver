"""Live streaming through the proxy, against a fake upstream HTTP layer (no network, no model).

Each test scripts the upstream's Server-Sent Events chunk by chunk. A scripted chunk can be an
``asyncio.Event``: the upstream then stalls until the test sets it, which is how the tests prove
that the client had its first output while the upstream was still writing.
"""

import asyncio
import json

from quiver.demo import demo_records
from quiver.pinned import CALL_TOOL, SEARCH_TOOL
from quiver.proxy import LoadoutProxy, build_app
from quiver.resilience import RawResponse, ResilienceConfig, UpstreamError
from quiver.streaming import AnthropicAccumulator, SSEParser

TASK = "restart the crashed docker container web"
WAIT = 2.0  # seconds; a test that would otherwise hang fails after this


# ---------------------------------------------------------------- fake upstream


class StreamHttp:
    """Each call plays the next script: a list of byte chunks, exceptions (raised at that point)
    and asyncio.Events (the stream stalls until the event is set). ``(status, body)`` answers
    with an HTTP error instead."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.calls = []
        self.consumed = 0
        self.finished = 0  # streams played to their end
        self.closed = 0

    async def __call__(self, url, payload, headers, connect_s):
        self.calls.append(json.loads(payload))
        script = self.scripts.pop(0)
        if isinstance(script, tuple):
            status, body = script

            async def err():
                yield json.dumps(body).encode()

            return RawResponse(status, {"content-type": "application/json"}, err(), _noop)
        fake = self

        async def close():
            fake.closed += 1

        async def gen():
            for item in script:
                if isinstance(item, asyncio.Event):
                    await asyncio.wait_for(item.wait(), WAIT)
                    continue
                if isinstance(item, Exception):
                    raise item
                fake.consumed += 1
                yield item
                await asyncio.sleep(0)
            fake.finished += 1

        return RawResponse(200, {"content-type": "text/event-stream"}, gen(), close)


async def _noop():
    return None


def fast(**kw):
    base = {"backoff_base_s": 0.001, "first_byte_s": 1.0, "idle_s": 1.0, "total_s": 5.0}
    return ResilienceConfig(**{**base, **kw})


# ---------------------------------------------------------------- upstream event builders


def a_sse(*events):
    return [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events]


def a_start(mid="msg_up"):
    return a_sse({"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant",
                                                       "model": "m", "content": [], "usage": {"input_tokens": 50}}})


def a_text(i, *pieces):
    return a_sse({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                 *({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": p}}
                   for p in pieces),
                 {"type": "content_block_stop", "index": i})


def a_tool(i, cid, name, args):
    raw = json.dumps(args)
    cut = len(raw) // 2  # the arguments arrive in two pieces, like a real stream
    return a_sse({"type": "content_block_start", "index": i,
                  "content_block": {"type": "tool_use", "id": cid, "name": name, "input": {}}},
                 {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta",
                                                                       "partial_json": raw[:cut]}},
                 {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta",
                                                                       "partial_json": raw[cut:]}},
                 {"type": "content_block_stop", "index": i})


def a_end(stop="end_turn", out=7):
    return a_sse({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                  "usage": {"output_tokens": out}}, {"type": "message_stop"})


def o_sse(*chunks, done=True):
    out = [f"data: {json.dumps({'id': 'chatcmpl-up', 'model': 'm', 'created': 1, **c})}\n\n".encode()
           for c in chunks]
    return out + ([b"data: [DONE]\n\n"] if done else [])


def o_delta(**delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


def o_finish(reason):
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def o_usage(prompt=40, completion=6):
    return {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


def o_call(i, cid, name, args):
    raw = json.dumps(args)
    cut = len(raw) // 2
    return [o_delta(tool_calls=[{"index": i, "id": cid, "type": "function",
                                 "function": {"name": name, "arguments": ""}}]),
            o_delta(tool_calls=[{"index": i, "function": {"arguments": raw[:cut]}}]),
            o_delta(tool_calls=[{"index": i, "function": {"arguments": raw[cut:]}}])]


# ---------------------------------------------------------------- client side


def anthropic_tools():
    return [{"name": r.qualified, "description": r.description, "input_schema": r.input_schema}
            for r in demo_records()]


def openai_tools():
    return [{"type": "function", "function": {"name": r.qualified, "description": r.description,
                                              "parameters": r.input_schema}} for r in demo_records()]


def events_of(texts):
    """Client SSE text -> [(event, data)] (data parsed unless it is [DONE])."""
    p = SSEParser()
    out = []
    for t in texts:
        for ev, data in p.feed(t):
            out.append((ev, data if data == "[DONE]" else json.loads(data)))
    return out


def check_anthropic(events):
    """The client stream is a well-formed Anthropic message stream; returns the message."""
    names = [e for e, _ in events]
    assert names[0] == "message_start" and names.count("message_start") == 1
    assert names[-2:] == ["message_delta", "message_stop"] and names.count("message_stop") == 1
    open_idx, next_idx = None, 0
    for ev, d in events:
        assert d["type"] == ev
        if ev == "content_block_start":
            assert open_idx is None and d["index"] == next_idx  # one block at a time, counting up
            open_idx, next_idx = d["index"], next_idx + 1
        elif ev in ("content_block_delta", "content_block_stop"):
            assert d["index"] == open_idx
            if ev == "content_block_stop":
                open_idx = None
    assert open_idx is None
    acc = AnthropicAccumulator()
    for ev, d in events:
        acc.feed(ev, json.dumps(d))
    assert acc.done
    return acc.result()


def check_openai(events):
    """A well-formed chat.completion.chunk stream: one id, choice 0, finish once, then [DONE]."""
    assert events[-1][1] == "[DONE]"
    chunks = [d for _, d in events[:-1]]
    assert len({c["id"] for c in chunks}) == 1
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    finishes = [ch["finish_reason"] for c in chunks for ch in c["choices"] if ch["finish_reason"]]
    assert len(finishes) == 1
    assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
    text = "".join(ch["delta"].get("content") or "" for c in chunks for ch in c["choices"])
    calls = [tc for c in chunks for ch in c["choices"] for tc in ch["delta"].get("tool_calls") or []]
    return text, calls, finishes[0], chunks


async def collect(stream, on_event=None):
    out = []
    async with asyncio.timeout(WAIT * 2):
        async for chunk in stream:
            out.append(chunk)
            if on_event:
                on_event(chunk)
    return out


def proxy(http, upstream="https://up.example", **kw):
    return LoadoutProxy(upstream=upstream, openai_upstream=upstream, http=http,
                        resilience=kw.pop("resilience", fast()), mode=kw.pop("mode", "pinned"), **kw)


# ---------------------------------------------------------------- pure text


async def test_anthropic_text_streams_before_upstream_finishes():
    gate = asyncio.Event()
    http = StreamHttp(a_start() + a_sse(
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}})
        + [gate] + a_sse(
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": ", world."}},
        {"type": "content_block_stop", "index": 0}) + a_end())
    p = proxy(http)
    assert p.mode == "pinned"
    seen_before_finish = []

    def on_event(chunk):
        if "Hello" in chunk:
            seen_before_finish.append(http.finished == 0)
            gate.set()  # only now may the upstream go on

    texts = await collect(p.stream_messages({"model": "m", "max_tokens": 100, "stream": True,
                                             "tools": anthropic_tools(),
                                             "messages": [{"role": "user", "content": "hi"}]}), on_event)
    assert seen_before_finish == [True]
    events = events_of(texts)
    msg = check_anthropic(events)
    assert msg["id"] == "msg_up" and msg["content"] == [{"type": "text", "text": "Hello, world."}]
    assert events[-2][1]["delta"]["stop_reason"] == "end_turn" and events[-2][1]["usage"]["output_tokens"] == 7
    assert http.calls[0]["stream"] is True


async def test_openai_text_streams_before_upstream_finishes():
    gate = asyncio.Event()
    http = StreamHttp(o_sse(o_delta(role="assistant", content=""), o_delta(content="Hel"), done=False) + [gate]
                      + o_sse(o_delta(content="lo."), o_finish("stop"), o_usage()))
    p = proxy(http)
    flags = []

    def on_event(chunk):
        if "Hel" in chunk:
            flags.append(http.finished == 0)
            gate.set()

    texts = await collect(p.stream_chat_completions({"model": "m", "stream": True,
                                                     "stream_options": {"include_usage": True},
                                                     "tools": openai_tools(),
                                                     "messages": [{"role": "user", "content": "hi"}]}), on_event)
    assert flags == [True]
    events = events_of(texts)
    text, calls, finish, chunks = check_openai(events)
    assert (text, calls, finish) == ("Hello.", [], "stop")
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["prompt_tokens"] == 40  # usage last, as asked
    assert all(ch["index"] == 0 for c in chunks for ch in c["choices"])


async def test_small_tool_list_streams_and_forwards_calls():
    http = StreamHttp(a_start() + a_text(0, "Reading.") + a_tool(1, "t1", "read_file", {"path": "a.txt"})
                      + a_end("tool_use"))
    p = proxy(http)
    tools = [{"name": "read_file", "description": "Read a file", "input_schema": {"type": "object"}}]
    msg = check_anthropic(events_of(await collect(p.stream_messages(
        {"stream": True, "tools": tools, "messages": [{"role": "user", "content": "x"}]}))))
    assert msg["content"] == [{"type": "text", "text": "Reading."},
                              {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a.txt"}}]
    assert msg["stop_reason"] == "tool_use"


# ---------------------------------------------------------------- text, hidden search, answer


async def test_anthropic_pinned_text_then_search_then_answer_is_one_message():
    restart = {"name": "docker__restart_container", "arguments": {"container": "web"}}
    gate = asyncio.Event()
    http = StreamHttp(
        a_start("msg_1") + a_text(0, "Let me ", "look.") + [gate]
        + a_tool(1, "s1", SEARCH_TOOL, {"task": TASK}) + a_end("tool_use"),
        a_start("msg_2") + a_text(0, "Restarting it.") + a_tool(1, "c1", CALL_TOOL, restart) + a_end("tool_use"),
        a_start("msg_3") + a_text(0, "Done.") + a_end(),
    )
    p = proxy(http)
    order = []

    def on_event(chunk):
        if "look." in chunk:
            order.append(("text", len(http.calls)))
            gate.set()

    body = {"model": "m", "max_tokens": 200, "stream": True, "tools": anthropic_tools(),
            "messages": [{"role": "user", "content": TASK}]}
    events = events_of(await collect(p.stream_messages(body), on_event))
    assert order == [("text", 1)]  # round 1's text went out before round 2 was even sent
    msg = check_anthropic(events)
    assert msg["id"] == "msg_1"  # the follow-up round continues the same client message
    assert msg["content"] == [
        {"type": "text", "text": "Let me look."},
        {"type": "text", "text": "Restarting it."},
        {"type": "tool_use", "id": "c1", "name": "docker__restart_container", "input": {"container": "web"}},
    ]
    assert msg["stop_reason"] == "tool_use"
    assert len(http.calls) == 2 and p.stats["searches"] == 1
    # The search result reached the upstream as a hidden turn.
    hidden = http.calls[1]["messages"]
    assert hidden[-2]["content"][1]["name"] == SEARCH_TOOL and hidden[-1]["content"][0]["tool_use_id"] == "s1"

    # Next client turn: its history holds the streamed message. The ledger puts the hidden
    # search turn back, so the upstream sees an exact extension of what it saw before.
    nxt = {**body, "messages": body["messages"] + [
        {"role": "assistant", "content": msg["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "restarted"}]}]}
    check_anthropic(events_of(await collect(p.stream_messages(nxt))))
    third = http.calls[2]["messages"]
    assert json.dumps(third[: len(http.calls[1]["messages"])]) == json.dumps(http.calls[1]["messages"])
    assert third[len(http.calls[1]["messages"])]["content"][-1]["name"] == CALL_TOOL  # upstream's own form
    assert p.stats["ledger_hits"] == 1


async def test_anthropic_native_search_then_answer():
    http = StreamHttp(
        a_start("msg_n") + a_text(0, "Searching.") + a_tool(1, "s1", SEARCH_TOOL, {"task": TASK}) + a_end("tool_use"),
        a_start("msg_m") + a_text(0, "The container is back.") + a_end(),
    )
    p = proxy(http, mode="native")
    assert p.mode == "native"
    msg = check_anthropic(events_of(await collect(p.stream_messages(
        {"stream": True, "tools": anthropic_tools(), "messages": [{"role": "user", "content": TASK}]}))))
    assert msg["id"] == "msg_n" and [b["text"] for b in msg["content"]] == ["Searching.", "The container is back."]
    refs = http.calls[1]["messages"][-1]["content"][0]["content"]
    assert "docker__restart_container" in [r["tool_name"] for r in refs]


async def test_openai_text_then_search_then_answer_is_one_message():
    restart = {"name": "docker__restart_container", "arguments": {"container": "web"}}
    http = StreamHttp(
        o_sse(o_delta(role="assistant", content="Looking. "), *o_call(0, "s1", SEARCH_TOOL, {"task": TASK}),
              o_finish("tool_calls"), o_usage()),
        o_sse(o_delta(role="assistant", content="On it."), *o_call(0, "c1", CALL_TOOL, restart),
              o_finish("tool_calls"), o_usage(90, 9)),
        o_sse(o_delta(role="assistant", content="Done."), o_finish("stop")),
    )
    p = proxy(http)
    body = {"stream": True, "stream_options": {"include_usage": True}, "tools": openai_tools(),
            "messages": [{"role": "user", "content": TASK}]}
    events = events_of(await collect(p.stream_chat_completions(body)))
    text, calls, finish, chunks = check_openai(events)
    assert text == "Looking. On it." and finish == "tool_calls"
    assert calls == [{"index": 0, "id": "c1", "type": "function",
                      "function": {"name": "docker__restart_container", "arguments": '{"container": "web"}'}}]
    assert chunks[-1]["usage"]["prompt_tokens"] == 90  # the last round's usage, as unstreamed
    assert http.calls[1]["messages"][-1]["role"] == "tool"  # the search answer went upstream only
    # The client sends back what it assembled: the ledger restores the hidden turn.
    echo = {"role": "assistant", "content": text, "tool_calls": [
        {"id": c["id"], "type": "function", "function": c["function"]} for c in calls]}
    nxt = {**body, "messages": body["messages"] + [echo, {"role": "tool", "tool_call_id": "c1", "content": "ok"}]}
    check_openai(events_of(await collect(p.stream_chat_completions(nxt))))
    n = len(http.calls[1]["messages"])
    assert json.dumps(http.calls[2]["messages"][:n]) == json.dumps(http.calls[1]["messages"])
    assert p.stats["ledger_hits"] == 1


# ---------------------------------------------------------------- real tool calls


async def test_openai_real_call_is_held_until_complete_then_forwarded():
    gate = asyncio.Event()
    head, first, second = o_call(0, "c9", CALL_TOOL, {"name": "slack__slack_post_message",
                                                      "arguments": {"channel_id": "C02", "text": "back"}})
    http = StreamHttp(o_sse(head, first, done=False) + [gate] + o_sse(second, o_finish("tool_calls")))
    p = proxy(http)
    sent = []

    async def release():
        await asyncio.sleep(0.05)
        sent.append(len(seen))  # nothing about the half-arrived call has gone out yet
        gate.set()

    seen = []
    task = asyncio.create_task(release())
    texts = await collect(p.stream_chat_completions({"stream": True, "tools": openai_tools(),
                                                     "messages": [{"role": "user", "content": "tell slack"}]}),
                          seen.append)
    await task
    assert sent == [0]
    _, calls, finish, _ = check_openai(events_of(texts))
    assert [(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [
        ("c9", "slack__slack_post_message", {"channel_id": "C02", "text": "back"})]
    assert finish == "tool_calls"


async def test_anthropic_core_tool_forwarded_and_bad_dispatch_healed_inside():
    bad = {"name": "docker__restart_container", "arguments": {}}  # missing "container"
    http = StreamHttp(
        a_start() + a_tool(0, "c1", CALL_TOOL, bad) + a_end("tool_use"),
        a_start() + a_tool(0, "c2", "slack__slack_post_message", {"channel_id": "C1", "text": "hi"})
        + a_end("tool_use"),
    )
    p = proxy(http, core=["slack__slack_post_message"])
    msg = check_anthropic(events_of(await collect(p.stream_messages(
        {"stream": True, "tools": anthropic_tools(), "messages": [{"role": "user", "content": TASK}]}))))
    assert msg["content"] == [{"type": "tool_use", "id": "c2", "name": "slack__slack_post_message",
                               "input": {"channel_id": "C1", "text": "hi"}}]
    assert p.stats["healed_calls"] == 1 and "container" in http.calls[1]["messages"][-1]["content"][0]["content"]


# ---------------------------------------------------------------- repetition abort


async def test_repetition_abort_mid_stream_closes_cleanly():
    loop = ["Checking the logs once more to be sure. "] * 2000
    http = StreamHttp(a_start() + a_text(0, "Here is what I found. ", *loop) + a_end())
    p = proxy(http)
    events = events_of(await collect(p.stream_messages(
        {"stream": True, "tools": anthropic_tools(), "messages": [{"role": "user", "content": "x"}]})))
    msg = check_anthropic(events)  # the open block was closed and the message ended properly
    delta = events[-2][1]
    assert delta["delta"]["stop_reason"] == "max_tokens" and delta["quiver"]["stopped"] == "repetition"
    assert msg["content"][0]["text"].startswith("Here is what I found.")
    assert http.consumed < 200 and p.stats["aborts"] == 1


async def test_openai_repetition_abort_finishes_with_length():
    loop = [o_delta(content="Checking the logs once more to be sure. ") for _ in range(2000)]
    http = StreamHttp(o_sse(o_delta(role="assistant", content=""), *loop, o_finish("stop")))
    p = proxy(http)
    events = events_of(await collect(p.stream_chat_completions(
        {"stream": True, "tools": openai_tools(), "messages": [{"role": "user", "content": "x"}]})))
    _, _, finish, chunks = check_openai(events)
    assert finish == "length" and chunks[-1]["quiver"]["stopped"] == "repetition"
    assert http.consumed < 200


# ---------------------------------------------------------------- upstream failures


async def test_upstream_drop_after_output_is_not_retried_and_ends_with_error_event():
    dropped = a_start() + a_sse(
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Partial ans"}},
    ) + [ConnectionResetError("reset")]
    http = StreamHttp(dropped, a_start() + a_text(0, "again") + a_end())
    p = proxy(http)
    events = events_of(await collect(p.stream_messages(
        {"stream": True, "tools": anthropic_tools(), "messages": [{"role": "user", "content": "x"}]})))
    assert len(http.calls) == 1 and p.stats.get("retries", 0) == 0
    names = [e for e, _ in events]
    assert names[0] == "message_start" and names[-1] == "error" and "message_stop" not in names
    assert events[-1][1]["error"]["type"] == "api_error" and "dropped" in events[-1][1]["error"]["message"]
    assert "".join(d["delta"].get("text", "") for e, d in events if e == "content_block_delta") == "Partial ans"


async def test_openai_drop_after_output_ends_with_error_chunk():
    dropped = o_sse(o_delta(role="assistant", content="Partial"), done=False) + [ConnectionResetError("reset")]
    http = StreamHttp(dropped, o_sse(o_delta(content="again"), o_finish("stop")))
    p = proxy(http)
    events = events_of(await collect(p.stream_chat_completions(
        {"stream": True, "tools": openai_tools(), "messages": [{"role": "user", "content": "x"}]})))
    assert len(http.calls) == 1
    assert events[-1][1] == "[DONE]" and events[-2][1]["error"]["type"] == "network"
    assert events[1][1]["choices"][0]["delta"] == {"content": "Partial"}


async def test_drop_before_any_output_is_retried_invisibly():
    # Only the message head had arrived: nothing reached the client, so a retry is safe.
    http = StreamHttp(a_start("msg_a") + [ConnectionResetError("reset")], a_start("msg_b") + a_text(0, "ok") + a_end())
    p = proxy(http)
    events = events_of(await collect(p.stream_messages(
        {"stream": True, "tools": anthropic_tools(), "messages": [{"role": "user", "content": "x"}]})))
    msg = check_anthropic(events)
    assert msg["id"] == "msg_b" and msg["content"] == [{"type": "text", "text": "ok"}]
    assert len(http.calls) == 2 and p.stats["retries"] == 1


async def test_failure_of_a_later_round_after_output_ends_with_error_event():
    http = StreamHttp(a_start() + a_text(0, "Looking.") + a_tool(1, "s1", SEARCH_TOOL, {"task": TASK})
                      + a_end("tool_use"),
                      (400, {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}))
    p = proxy(http)
    events = events_of(await collect(p.stream_messages(
        {"stream": True, "tools": anthropic_tools(), "messages": [{"role": "user", "content": TASK}]})))
    assert [e for e, _ in events][-1] == "error" and "Looking." in json.dumps(events)
    assert events[-1][1]["error"]["type"] == "invalid_request_error"  # the provider's own type


async def test_failure_before_output_raises_for_a_plain_http_error():
    http = StreamHttp((400, {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}))
    p = proxy(http)
    stream = p.stream_messages({"stream": True, "tools": anthropic_tools(),
                                "messages": [{"role": "user", "content": "x"}]})
    try:
        await anext(stream)
    except UpstreamError as e:
        assert e.kind == "client" and e.status == 400
    else:
        raise AssertionError("expected an UpstreamError")


async def test_client_going_away_cancels_the_upstream():
    gate = asyncio.Event()  # never set: the upstream would stall forever
    http = StreamHttp(a_start() + a_text(0, "first words") + [gate] + a_end())
    p = proxy(http)
    stream = p.stream_messages({"stream": True, "tools": anthropic_tools(),
                                "messages": [{"role": "user", "content": "x"}]})
    assert "message_start" in await asyncio.wait_for(anext(stream), WAIT)
    await stream.aclose()
    assert http.closed == 1 and http.finished == 0


# ---------------------------------------------------------------- the HTTP app


async def asgi_post(app, path, body):
    """POST through the ASGI app directly; returns (status, headers, body bytes)."""
    sent = {"status": None, "headers": {}, "body": b""}
    raw = json.dumps(body).encode()
    msgs = [{"type": "http.request", "body": raw, "more_body": False}]

    async def receive():
        if msgs:
            return msgs.pop(0)
        await asyncio.sleep(WAIT)
        return {"type": "http.disconnect"}

    async def send(m):
        if m["type"] == "http.response.start":
            sent["status"] = m["status"]
            sent["headers"] = {k.decode(): v.decode() for k, v in m["headers"]}
        elif m["type"] == "http.response.body":
            sent["body"] += m.get("body", b"")

    scope = {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": [(b"content-type", b"application/json")], "http_version": "1.1", "scheme": "http",
             "server": ("test", 80), "client": ("test", 1), "root_path": "", "asgi": {"version": "3.0"}}
    async with asyncio.timeout(WAIT * 2):
        await app(scope, receive, send)
    return sent["status"], sent["headers"], sent["body"]


async def test_app_streams_sse_and_maps_early_failures_to_http_status():
    http = StreamHttp(a_start() + a_text(0, "hi") + a_end(),
                      (429, {"error": {"message": "Rate limit exceeded"}}))
    p = proxy(http, resilience=fast(max_attempts=1))
    app = build_app(p)
    body = {"stream": True, "tools": anthropic_tools(), "messages": [{"role": "user", "content": "x"}]}
    status, headers, raw = await asgi_post(app, "/v1/messages", body)
    assert status == 200 and headers["content-type"].startswith("text/event-stream")
    check_anthropic(events_of([raw.decode()]))
    status, _, raw = await asgi_post(app, "/v1/messages", body)
    assert status == 429 and json.loads(raw)["error"]["type"] == "rate_limit_error"


# ---------------------------------------------------------------- a retried round starts afresh (#2)


def _answered_and_used(req):
    """(tool_result ids, tool_use ids) of an Anthropic request."""
    used = {b["id"] for m in req["messages"] if m["role"] == "assistant" and isinstance(m["content"], list)
            for b in m["content"] if b.get("type") == "tool_use"}
    answered = {b["tool_use_id"] for m in req["messages"] if m["role"] == "user" and isinstance(m["content"], list)
                for b in m["content"] if b.get("type") == "tool_result"}
    return answered, used


async def test_pinned_stream_retry_does_not_answer_calls_from_the_failed_attempt():
    # Attempt 1 is a search call that completes, then the stream drops before message_stop:
    # nothing reached the client, so the round is retried and the retry has a new call id.
    dropped = a_start("msg_a") + a_tool(0, "toolu_A", SEARCH_TOOL, {"task": TASK})
    http = StreamHttp(dropped, a_start("msg_b") + a_tool(0, "toolu_B", SEARCH_TOOL, {"task": TASK}) + a_end("tool_use"),
                      a_start("msg_c") + a_text(0, "done") + a_end())
    p = proxy(http)
    msg = check_anthropic(events_of(await collect(p.stream_messages(
        {"stream": True, "tools": anthropic_tools(), "messages": [{"role": "user", "content": TASK}]}))))
    assert msg["content"] == [{"type": "text", "text": "done"}] and p.stats["retries"] == 1
    answered, used = _answered_and_used(http.calls[2])
    assert answered == used == {"toolu_B"}


async def test_openai_pinned_stream_retry_does_not_answer_calls_from_the_failed_attempt():
    # The call is complete (finish_reason came) but the stream drops before [DONE].
    dropped = o_sse(o_delta(role="assistant"), *o_call(0, "call_A", SEARCH_TOOL, {"task": TASK}),
                    o_finish("tool_calls"), done=False)
    http = StreamHttp(dropped,
                      o_sse(o_delta(role="assistant"), *o_call(0, "call_B", SEARCH_TOOL, {"task": TASK}),
                            o_finish("tool_calls")),
                      o_sse(o_delta(content="done"), o_finish("stop")))
    p = proxy(http)
    text, calls, finish, _ = check_openai(events_of(await collect(p.stream_chat_completions(
        {"stream": True, "tools": openai_tools(), "messages": [{"role": "user", "content": TASK}]}))))
    assert text == "done" and finish == "stop" and not calls
    req = http.calls[2]
    used = {c["id"] for m in req["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []}
    answered = {m["tool_call_id"] for m in req["messages"] if m["role"] == "tool"}
    assert answered == used == {"call_B"}


async def test_native_stream_retry_without_a_search_does_not_start_another_round():
    # Attempt 1 searched and dropped; the retry answers directly. The dropped search must not
    # make the proxy go round again with nothing to answer.
    http = StreamHttp(a_start("msg_a") + a_tool(0, "toolu_A", SEARCH_TOOL, {"task": TASK}),
                      a_start("msg_b") + a_text(0, "no tools needed") + a_end())
    p = proxy(http, mode="native")
    msg = check_anthropic(events_of(await collect(p.stream_messages(
        {"stream": True, "tools": anthropic_tools(), "messages": [{"role": "user", "content": TASK}]}))))
    assert msg["content"] == [{"type": "text", "text": "no tools needed"}] and len(http.calls) == 2


# ---------------------------------------------------------------- web pages can't drive the proxy (#9)


async def asgi_request(app, path, body=b"", headers=(), method="POST"):
    sent = {"status": None, "body": b""}
    msgs = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return msgs.pop(0) if msgs else {"type": "http.disconnect"}

    async def send(m):
        if m["type"] == "http.response.start":
            sent["status"] = m["status"]
        elif m["type"] == "http.response.body":
            sent["body"] += m.get("body", b"")

    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": [(k.encode(), v.encode()) for k, v in headers], "http_version": "1.1", "scheme": "http",
             "server": ("127.0.0.1", 8787), "client": ("127.0.0.1", 5555), "root_path": "", "asgi": {"version": "3.0"}}
    async with asyncio.timeout(WAIT):
        await app(scope, receive, send)
    return sent["status"], sent["body"]


def _guarded_app(**guard):
    from quiver.proxy import RequestGuard

    keys = []

    async def http(url, payload, headers, connect_s):
        keys.append(headers.get("x-api-key") or headers.get("authorization"))
        return await StreamHttp(a_start() + a_text(0, "ok") + a_end())(url, payload, headers, connect_s)

    p = LoadoutProxy(upstream="https://up.example", openai_upstream="https://up.example", api_key="sk-SERVER-KEY",
                     http=http, resilience=fast())
    return build_app(p, RequestGuard(**guard)), keys


BODY_JSON = json.dumps({"model": "x", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}).encode()
LOCAL = ("host", "127.0.0.1:8787")
JSON_CT = ("content-type", "application/json")


async def test_cross_site_simple_post_is_refused_and_never_reaches_the_upstream():
    app, keys = _guarded_app()
    for path in ("/v1/messages", "/v1/chat/completions"):
        status, _ = await asgi_request(app, path, BODY_JSON, [("content-type", "text/plain"), LOCAL,
                                                               ("origin", "https://evil.example")])
        assert status == 403
        # Without Origin (old browsers), the text/plain body alone is refused.
        status, _ = await asgi_request(app, path, BODY_JSON, [("content-type", "text/plain;charset=UTF-8"), LOCAL])
        assert status == 415
        status, _ = await asgi_request(app, path, BODY_JSON, [JSON_CT, LOCAL, ("sec-fetch-site", "cross-site")])
        assert status == 403
    assert keys == []


async def test_dns_rebinding_host_is_refused():
    app, keys = _guarded_app()
    status, body = await asgi_request(app, "/v1/messages", BODY_JSON, [JSON_CT, ("host", "attacker.example:8787"),
                                                                       ("sec-fetch-site", "same-origin")])
    assert status == 403 and json.loads(body)["error"]["type"] == "permission_error"
    status, _ = await asgi_request(app, "/quiver/stats", headers=[("host", "attacker.example:8787")], method="GET")
    assert status == 403
    assert keys == []


async def test_agent_apps_and_allowed_origins_still_work():
    app, keys = _guarded_app(allowed_origins=frozenset({"https://mine.example"}),
                             allowed_hosts=frozenset({"quiver.internal"}))
    for hdrs in ([JSON_CT, LOCAL], [JSON_CT, ("host", "localhost:8787")], [JSON_CT, ("host", "[::1]:8787")],
                 [JSON_CT, ("host", "192.168.1.20:8787")], [JSON_CT, ("host", "quiver.internal:8787")],
                 [("content-type", "application/json; charset=utf-8"), LOCAL],
                 [JSON_CT, LOCAL, ("origin", "https://mine.example"), ("sec-fetch-site", "cross-site")]):
        status, body = await asgi_request(app, "/v1/messages", BODY_JSON, hdrs)
        assert status == 200, (hdrs, body)
    assert keys and set(keys) == {"sk-SERVER-KEY"}
    status, _ = await asgi_request(app, "/quiver/stats", headers=[LOCAL], method="GET")
    assert status == 200


async def test_malformed_json_is_a_400_in_the_clients_format():
    app, _ = _guarded_app()
    status, body = await asgi_request(app, "/v1/chat/completions", b"{not json", [JSON_CT, LOCAL])
    assert status == 400 and json.loads(body)["error"]["type"] == "invalid_request_error"
    status, body = await asgi_request(app, "/v1/messages", b"[1, 2]", [JSON_CT, LOCAL])
    assert status == 400 and json.loads(body)["type"] == "error"


# ---------------------------------------------------------------- nothing waits forever (#20)


async def test_pump_ends_when_run_is_cancelled_from_inside():
    from quiver.proxy import StreamAborted, _pump

    async def run(emit):
        await emit("event: a\n\n")
        raise asyncio.CancelledError()  # e.g. a stray cancel from an inner cancel scope

    it = _pump(run)
    assert await anext(it) == "event: a\n\n"
    try:
        await asyncio.wait_for(anext(it), WAIT)
    except StreamAborted:
        pass
    else:
        raise AssertionError("expected StreamAborted")


async def test_app_maps_an_aborted_stream_before_output_to_an_http_error():
    p = proxy(StreamHttp())

    async def run(*a, **k):
        raise asyncio.CancelledError()

    p._stream = run
    status, _, raw = await asgi_post(build_app(p), "/v1/messages",
                                     {"stream": True, "messages": [{"role": "user", "content": "x"}]})
    assert status == 502 and json.loads(raw)["type"] == "error"


async def test_error_body_that_stalls_is_cut_at_the_idle_timeout():
    gate = asyncio.Event()  # never set: the error body never finishes

    async def http(url, payload, headers, connect_s):
        async def body():
            yield b'{"error": {"message": "over'
            await gate.wait()

        return RawResponse(500, {"content-type": "application/json"}, body(), _noop)

    p = proxy(http, resilience=fast(max_attempts=1, idle_s=0.1, total_s=30))
    start = asyncio.get_running_loop().time()
    try:
        await p.messages({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "x"}]})
    except UpstreamError as e:
        assert e.status == 500 and e.kind == "server"
    else:
        raise AssertionError("expected an UpstreamError")
    assert asyncio.get_running_loop().time() - start < 1.0


async def test_plain_json_answer_that_stalls_is_a_timeout_not_a_hang():
    gate = asyncio.Event()

    async def http(url, payload, headers, connect_s):
        async def body():
            yield b'{"id": "m", "content": ['
            await gate.wait()

        return RawResponse(200, {"content-type": "application/json"}, body(), _noop)

    p = proxy(http, resilience=fast(max_attempts=1, idle_s=0.1, total_s=30))
    try:
        await asyncio.wait_for(p.messages({"model": "m", "max_tokens": 5,
                                           "messages": [{"role": "user", "content": "x"}]}), WAIT)
    except UpstreamError as e:
        assert e.kind == "timeout"
    else:
        raise AssertionError("expected a timeout")
