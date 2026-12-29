"""Flaky providers and runaway models, against a fake HTTP layer (no network)."""

import asyncio
import json
from pathlib import Path

import pytest

from quiver.proxy import LoadoutProxy
from quiver.repetition import RepetitionDetector
from quiver.resilience import (
    DOWN,
    UNKNOWN,
    UP,
    CircuitBreaker,
    RawResponse,
    ResilienceConfig,
    Upstream,
    UpstreamError,
    UpstreamRouter,
    UpstreamSpec,
    classify,
    retry_after,
)
from quiver.streaming import OpenAIAccumulator, SSEParser


def sse(events):
    return [f"event: {e.get('type', 'message')}\ndata: {json.dumps(e)}\n\n".encode() for e in events]


def anthropic_stream(texts, stop="end_turn"):
    ev = [{"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "x",
                                                "usage": {"input_tokens": 10}}},
          {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}]
    ev += [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}} for t in texts]
    ev += [{"type": "content_block_stop", "index": 0},
           {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 5}},
           {"type": "message_stop"}]
    return sse(ev)


class FakeHttp:
    """Each call takes the next scripted reply: (status, headers, chunks, delays) or an exception."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.consumed = 0
        self.closed = 0
        self.in_flight = 0
        self.max_in_flight = 0

    async def __call__(self, url, payload, headers, connect_s):
        self.calls.append((url, json.loads(payload)))
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        status, hdrs, chunks, delay = (list(step) + [0])[:4]
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        fake = self

        async def gen():
            for c in chunks:
                if delay:
                    await asyncio.sleep(delay)
                if isinstance(c, Exception):
                    raise c
                fake.consumed += 1
                yield c

        async def close():
            fake.in_flight -= 1
            fake.closed += 1

        return RawResponse(status, {"content-type": "text/event-stream", **hdrs}, gen(), close)


def fast(**kw):
    base = {"backoff_base_s": 0.001, "concurrency_base_s": 0.001, "rate_limit_base_s": 0.001,
            "first_byte_s": 1.0, "idle_s": 1.0, "total_s": 5.0}
    return ResilienceConfig(**{**base, **kw})


def upstream(http, cfg=None, waits=None, **spec):
    async def sleep(s):
        if waits is not None:
            waits.append(s)

    return Upstream(UpstreamSpec("https://up.example", spec.pop("shape", "anthropic"), **spec), cfg or fast(),
                    http, {}, sleep=sleep)


BODY = {"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}


# ---------------------------------------------------------------- (a) output safety

async def test_default_output_cap_only_when_client_sets_none():
    seen = []

    async def t(body, headers):
        seen.append(body)
        return {"content": [{"type": "text", "text": "ok"}]}

    p = LoadoutProxy(transport=t, resilience=ResilienceConfig(default_max_tokens=8192))
    await p.messages({"messages": [{"role": "user", "content": "x"}]})
    await p.messages({"max_tokens": 50, "messages": [{"role": "user", "content": "x"}]})
    await p.chat_completions({"max_completion_tokens": 70, "messages": [{"role": "user", "content": "x"}]})
    assert seen[0]["max_tokens"] == 8192 and seen[1]["max_tokens"] == 50
    assert "max_tokens" not in seen[2] and seen[2]["max_completion_tokens"] == 70


async def test_degenerate_stream_is_aborted_and_trimmed():
    loop = ["Checking the logs once more to be sure. "] * 2000
    http = FakeHttp([(200, {}, anthropic_stream(["Here is what I found. "] + loop))])
    p = LoadoutProxy(upstream="https://up.example", http=http)
    out = await p.messages(BODY)
    assert out["stop_reason"] == "max_tokens" and out["quiver"]["stopped"] == "repetition"
    text = out["content"][0]["text"]
    assert text.startswith("Here is what I found.") and text.count("Checking the logs") == 1
    assert http.consumed < 200  # stopped early instead of reading 2000 deltas
    assert http.closed == 1 and p.stats["aborts"] == 1


async def test_natural_text_is_not_flagged():
    for path in ("README.md", "src/quiver/proxy.py"):
        text = Path(path).read_text()
        d = RepetitionDetector()
        for i in range(0, len(text), 40):
            assert not d.feed(text[i : i + 40]), (path, d.ratio)


# ---------------------------------------------------------------- (b) transport

async def test_first_byte_timeout_then_retry():
    http = FakeHttp([(200, {}, anthropic_stream(["late"]), 0.3), (200, {}, anthropic_stream(["ok"]))])
    up = upstream(http, fast(first_byte_s=0.1))
    out = await up.complete(BODY, {})
    assert out["content"][0]["text"] == "ok"
    assert up.stats["timeouts"] == 1 and up.stats["retries"] == 1


async def test_connect_error_and_dropped_stream_are_retried():
    dropped = anthropic_stream(["par"])[:3] + [ConnectionResetError("reset")]
    http = FakeHttp([ConnectionRefusedError("refused"), (200, {}, dropped), (200, {}, anthropic_stream(["ok"]))])
    up = upstream(http)
    assert (await up.complete(BODY, {}))["content"][0]["text"] == "ok"
    assert up.stats["retries"] == 2


async def test_retry_after_honoured_and_429_kinds():
    waits = []
    http = FakeHttp([(429, {"retry-after": "2"}, [b'{"error":{"message":"slow down"}}']),
                     (200, {}, anthropic_stream(["ok"]))])
    up = upstream(http, waits=waits)
    await up.complete(BODY, {})
    assert waits == [2.0]
    # Concurrency vs rate limit: from the provider's quota headers, else its own error.
    conc = classify(429, {"x-ratelimit-remaining-requests": "12"}, {})
    spent = classify(429, {"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "6m0s"}, {})
    said = classify(429, {}, {"error": {"message": "Too many concurrent requests for this key"}})
    plain = classify(429, {}, {"error": {"message": "Rate limit exceeded"}})
    assert (conc.kind, said.kind, spent.kind, plain.kind) == ("concurrency", "concurrency", "rate_limit", "rate_limit")
    assert spent.retry_after == 360
    cfg = ResilienceConfig()
    u = Upstream(UpstreamSpec("x"), cfg, http)
    assert u.wait_for(conc, 0) <= cfg.concurrency_base_s < cfg.rate_limit_base_s / 2 <= u.wait_for(plain, 0)
    assert retry_after({"retry-after-ms": "1500"}) == 1.5


async def test_5xx_retried_4xx_not():
    http = FakeHttp([(503, {}, [b"busy"]), (529, {}, [b"overloaded"]), (200, {}, anthropic_stream(["ok"]))])
    up = upstream(http)
    assert (await up.complete(BODY, {}))["content"][0]["text"] == "ok" and up.stats["retries"] == 2
    bad = FakeHttp([(400, {}, [b'{"error":{"type":"invalid_request_error","message":"no"}}'])])
    up = upstream(bad)
    with pytest.raises(UpstreamError) as e:
        await up.complete(BODY, {})
    assert e.value.kind == "client" and len(bad.calls) == 1


async def test_no_retry_after_partial_output_was_delivered():
    dropped = anthropic_stream(["Hello, ", "wor"])[:4] + [ConnectionResetError("reset")]
    http = FakeHttp([(200, {}, dropped), (200, {}, anthropic_stream(["again"]))])
    up = upstream(http)
    got = []
    with pytest.raises(UpstreamError) as e:
        await up.complete(BODY, {}, on_delta=got.append)
    assert e.value.delivered and not e.value.failover and len(http.calls) == 1
    assert "".join(got) == "Hello, wor"


async def test_openai_stream_accumulates_tool_calls():
    chunks = [{"id": "c", "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}]},
              {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "t1", "type": "function",
                                                                   "function": {"name": "quiver_call", "arguments": ""}}]}}]},
              {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"name":'}}]}}]},
              {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"x"}'}}]}}]},
              {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
              {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}}]
    raw = [f"data: {json.dumps(c)}\r\n\r\n".encode() for c in chunks] + [b"data: [DONE]\n\n"]
    http = FakeHttp([(200, {}, raw)])
    out = await upstream(http, shape="openai").complete({"model": "m", "messages": []}, {"authorization": "Bearer k"})
    msg = out["choices"][0]["message"]
    assert msg["tool_calls"][0]["function"] == {"name": "quiver_call", "arguments": '{"name":"x"}'}
    assert out["choices"][0]["finish_reason"] == "tool_calls" and out["usage"]["prompt_tokens"] == 9
    sent = http.calls[0][1]
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    p = SSEParser()
    assert p.feed(b"data: {\"a\"") == [] and p.feed(b":1}\n\n") == [("message", '{"a":1}')]
    assert OpenAIAccumulator().feed("message", "[DONE]") == ""


# ---------------------------------------------------------------- (c) concurrency limiter

async def test_concurrency_limiter_queues():
    http = FakeHttp([(200, {}, anthropic_stream(["ok"]), 0.02)])
    p = LoadoutProxy(upstream="https://up.example", http=http, resilience=fast(max_concurrency=1))
    outs = await asyncio.gather(*(p.messages(BODY) for _ in range(4)))
    assert all(o["content"][0]["text"] == "ok" for o in outs)
    assert http.max_in_flight == 1 and p.stats["queued"] >= 1 and p.stats["retries"] == 0


# ---------------------------------------------------------------- (d) circuit breaker + fallback

async def test_breaker_trips_and_falls_back():
    calls = []

    primary = FakeHttp([(503, {}, [b"down"])])
    backup = FakeHttp([(200, {}, anthropic_stream(["from backup"]))])

    async def http(url, payload, headers, connect_s):
        calls.append(url)
        return await (primary if "primary" in url else backup)(url, payload, headers, connect_s)

    cfg = fast(max_attempts=2, breaker_threshold=2, breaker_cooldown_s=60,
               fallbacks=[UpstreamSpec("https://backup.example", "anthropic", model="backup-model")])
    p = LoadoutProxy(upstream="https://primary.example", http=http, resilience=cfg)
    out = await p.messages(BODY)
    assert out["content"][0]["text"] == "from backup"
    assert p.stats["breaker_trips"] == 1 and p.stats["fallbacks"] == 1
    assert backup.calls[0][1]["model"] == "backup-model"
    n = len(primary.calls)
    await p.messages(BODY)  # circuit open: the primary is not even tried
    assert len(primary.calls) == n


def test_breaker_half_open_trial():
    now = [0.0]
    b = CircuitBreaker(threshold=2, cooldown_s=10, clock=lambda: now[0])
    assert not b.settle(b.acquire(), DOWN) and b.settle(b.acquire(), DOWN) and b.state == "open"
    assert b.acquire() is None
    now[0] = 11
    trial = b.acquire()
    assert trial and trial.trial and b.acquire() is None  # one trial at a time
    assert b.settle(trial, DOWN) and b.state == "open" and b.trips == 2  # the trial failed: open again
    now[0] = 22
    trial = b.acquire()
    b.settle(trial, UP)
    assert b.state == "closed" and b.acquire()


@pytest.mark.parametrize("outcome", [UP, UNKNOWN])
def test_breaker_trial_that_does_not_fail_frees_the_circuit(outcome):
    """A trial that gets an answer (even a 4xx) closes the circuit; one that teaches nothing
    (cancelled) lets the next request be the trial. Either way the upstream is usable again."""
    now = [0.0]
    b = CircuitBreaker(threshold=1, cooldown_s=10, clock=lambda: now[0])
    b.settle(b.acquire(), DOWN)
    now[0] = 11
    trial = b.acquire()
    b.settle(trial, outcome)
    b.settle(trial, DOWN)  # settling twice is harmless
    assert b.available()
    nxt = b.acquire()
    assert nxt is not None and nxt.trial == (outcome == UNKNOWN)


def _breaker_proxy_parts(script, clock, **kw):
    http = FakeHttp(script)
    up = Upstream(UpstreamSpec("https://up"), fast(**kw), http, clock=lambda: clock[0])
    return http, up, UpstreamRouter([up])


async def test_breaker_recovers_after_trial_request_fails_with_client_error():
    clock = [0.0]
    err = [b'{"error":{"message":"boom"}}']
    bad = [b'{"error":{"type":"invalid_request_error","message":"bad"}}']
    _, up, router = _breaker_proxy_parts([(500, {}, err), (500, {}, err), (400, {}, bad),
                                          (200, {}, anthropic_stream(["hi"]))], clock,
                                         breaker_threshold=2, breaker_cooldown_s=10, max_attempts=1)
    for _ in range(2):
        with pytest.raises(UpstreamError):
            await router.complete({"messages": []}, {})
    assert up.breaker.state == "open"
    clock[0] = 11  # cooldown over: the next request is the trial
    with pytest.raises(UpstreamError) as e:
        await router.complete({"messages": []}, {})
    assert e.value.kind == "client"
    clock[0] = 1000
    res = await router.complete({"messages": []}, {})
    assert res["content"][0]["text"] == "hi"


async def test_breaker_recovers_after_trial_request_is_cancelled():
    clock = [0.0]
    gate = asyncio.Event()
    n = [0]

    async def http(url, payload, headers, connect_s):
        n[0] += 1
        if n[0] == 1:
            return RawResponse(500, {}, _chunks([b"{}"]), _noop)
        if n[0] == 2:
            await gate.wait()  # the trial hangs until the client goes away
        return RawResponse(200, {"content-type": "text/event-stream"}, _chunks(anthropic_stream(["hi"])), _noop)

    up = Upstream(UpstreamSpec("https://up"), fast(breaker_threshold=1, breaker_cooldown_s=10, max_attempts=1),
                  http, clock=lambda: clock[0])
    router = UpstreamRouter([up])
    with pytest.raises(UpstreamError):
        await router.complete({"messages": []}, {})
    clock[0] = 11
    t = asyncio.create_task(router.complete({"messages": []}, {}))
    await asyncio.sleep(0.05)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    clock[0] = 1000
    res = await router.complete({"messages": []}, {})
    assert res["content"][0]["text"] == "hi"


async def test_breaker_trial_with_a_non_json_200_body_is_settled():
    """A 200 that is neither a stream nor JSON is an upstream fault, not a crash that leaks the trial."""
    clock = [0.0]
    _, up, router = _breaker_proxy_parts([(500, {}, [b"x"]),
                                          (200, {"content-type": "text/html"}, [b"<html>captive portal</html>"]),
                                          (200, {}, anthropic_stream(["hi"]))], clock,
                                         breaker_threshold=1, breaker_cooldown_s=10, max_attempts=1)
    with pytest.raises(UpstreamError):
        await router.complete({"messages": []}, {})
    clock[0] = 11
    with pytest.raises(UpstreamError) as e:
        await router.complete({"messages": []}, {})
    assert e.value.kind == "server" and up.breaker.state == "open"  # the trial failed: open again
    clock[0] = 30
    assert (await router.complete({"messages": []}, {}))["content"][0]["text"] == "hi"


async def _chunks(cs):
    for c in cs:
        yield c


async def _noop():
    pass


async def test_all_upstreams_down_fails_fast_with_retry_after():
    http = FakeHttp([(500, {}, [b"x"])])
    p = LoadoutProxy(upstream="https://up.example", http=http, resilience=fast(max_attempts=1, breaker_threshold=1))
    with pytest.raises(UpstreamError):
        await p.messages(BODY)
    with pytest.raises(UpstreamError) as e:
        await p.messages(BODY)
    assert e.value.kind == "circuit_open" and e.value.retry_after > 0 and len(http.calls) == 1


# ---------------------------------------------------------------- UTF-8 split across chunks (#4)

def test_sse_parser_keeps_utf8_split_across_chunks():
    data = 'data: {"t":"caf\u00e9 \U0001F600 \u65e5\u672c"}\n\n'.encode()
    for cut in range(1, len(data)):  # every split point, including inside each multi-byte character
        p = SSEParser()
        out = p.feed(data[:cut]) + p.feed(data[cut:])
        assert json.loads(out[0][1])["t"] == "caf\u00e9 \U0001F600 \u65e5\u672c", cut


def test_sse_parser_byte_by_byte():
    data = "".join(f'event: e\ndata: {{"t":"\u00fc\u00df {i} \U0001F680"}}\n\n' for i in range(3)).encode()
    p = SSEParser()
    out = [ev for b in data for ev in p.feed(bytes([b]))]
    assert [json.loads(d)["t"] for _, d in out] == [f"\u00fc\u00df {i} \U0001F680" for i in range(3)]


async def test_upstream_keeps_tool_arguments_split_mid_character():
    """Through the whole upstream path: a tool call's JSON arguments with non-ASCII text, the
    network chunks cut inside characters."""
    events = [
        {"type": "message_start", "message": {"id": "m", "role": "assistant", "model": "x", "usage": {}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "w",
                                                                      "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta",
                                                              "partial_json": '{"body": "na\u00efve \u2603"}'}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"}]
    # Raw UTF-8 on the wire, as providers send it (not \u escapes).
    stream = b"".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n".encode() for e in events)
    assert "\u00ef".encode() in stream
    chunks = [stream[i:i + 7] for i in range(0, len(stream), 7)]
    up = Upstream(UpstreamSpec("https://up"), fast(), FakeHttp([(200, {}, chunks)]))
    res = await up.complete({"messages": []}, {})
    assert res["content"][0]["input"] == {"body": "na\u00efve \u2603"}


# ---------------------------------------------------------------- output cap in the field the upstream takes (#16)

def openai_sse(text="ok"):
    chunks = [{"id": "c", "model": "m", "created": 1, "choices": [{"index": 0, "delta": {"content": text},
                                                                    "finish_reason": None}]},
              {"id": "c", "model": "m", "created": 1, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
    return [f"data: {json.dumps(c)}\n\n".encode() for c in chunks] + [b"data: [DONE]\n\n"]


class FieldStrictHttp:
    """An OpenAI-format upstream that rejects some request fields with a 400, the way OpenAI's
    reasoning models reject max_tokens and strict compatible servers reject fields they don't know."""

    def __init__(self, rejects=(), reject_all=False):
        self.rejects = set(rejects)
        self.reject_all = reject_all
        self.calls = []

    async def __call__(self, url, payload, headers, connect_s):
        body = json.loads(payload)
        self.calls.append(body)
        bad = sorted(self.rejects & body.keys())
        if bad or self.reject_all:
            msg = (f"Unsupported parameter: '{bad[0]}'" if bad else "messages: invalid").encode()
            err = b'{"error":{"type":"invalid_request_error","message":"' + msg + b'"}}'
            return RawResponse(400, {"content-type": "application/json"}, _chunks([err]), _noop)
        return RawResponse(200, {"content-type": "text/event-stream"}, _chunks(openai_sse()), _noop)


CHAT = {"model": "reasoner", "messages": [{"role": "user", "content": "hi"}]}


async def test_output_cap_on_chat_completions_uses_max_completion_tokens():
    http = FieldStrictHttp(rejects={"max_tokens"})  # like OpenAI's o-series and gpt-5
    p = LoadoutProxy(openai_upstream="https://api.example/v1", http=http,
                     resilience=fast(default_max_tokens=4096))
    out = await p.chat_completions(dict(CHAT))
    assert out["choices"][0]["message"]["content"] == "ok"
    assert len(http.calls) == 1 and http.calls[0]["max_completion_tokens"] == 4096
    assert "max_tokens" not in http.calls[0]


async def test_output_cap_falls_back_to_the_field_a_compatible_server_knows_and_remembers_it(tmp_path):
    from quiver.proxy import CapabilityCache

    http = FieldStrictHttp(rejects={"max_completion_tokens"})
    cache = tmp_path / "caps.json"
    p = LoadoutProxy(openai_upstream="https://compat.example/v1", http=http,
                     resilience=fast(default_max_tokens=4096), capabilities=CapabilityCache(cache))
    assert (await p.chat_completions(dict(CHAT)))["choices"][0]["message"]["content"] == "ok"
    assert [("max_completion_tokens" in c, c.get("max_tokens")) for c in http.calls] == [(True, None), (False, 4096)]
    # Learned, and kept across a restart: the next request goes straight to max_tokens.
    again = LoadoutProxy(openai_upstream="https://compat.example/v1", http=http,
                         resilience=fast(default_max_tokens=4096), capabilities=CapabilityCache(cache))
    lines = [c async for c in again.stream_chat_completions({**CHAT, "stream": True})]
    assert any('"ok"' in x for x in lines) and len(http.calls) == 3 and http.calls[2]["max_tokens"] == 4096


async def test_a_request_refused_whatever_the_cap_field_raises_and_teaches_nothing():
    http = FieldStrictHttp(reject_all=True)
    p = LoadoutProxy(openai_upstream="https://api.example/v1", http=http, resilience=fast())
    with pytest.raises(UpstreamError) as e:
        await p.chat_completions(dict(CHAT))
    assert e.value.status == 400 and "messages: invalid" in e.value.message
    assert len(http.calls) == 3 and "max_tokens" not in http.calls[2] and "max_completion_tokens" not in http.calls[2]
    assert p.capabilities.get_feature("output_cap_field", "https://api.example/v1", "reasoner") == (False, None)
    # The client's own cap is never second-guessed: one try, as sent.
    with pytest.raises(UpstreamError):
        await p.chat_completions({**CHAT, "max_tokens": 10})
    assert len(http.calls) == 4 and http.calls[3]["max_tokens"] == 10


async def test_anthropic_output_cap_stays_max_tokens():
    http = FakeHttp([(200, {}, anthropic_stream(["ok"]))])
    p = LoadoutProxy(upstream="https://up.example", http=http, resilience=fast(default_max_tokens=4096))
    await p.messages({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert http.calls[0][1]["max_tokens"] == 4096 and "max_completion_tokens" not in http.calls[0][1]
