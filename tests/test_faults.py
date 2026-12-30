"""Fault types on proxy error responses and mid-stream error events, in both wire formats."""

import asyncio
import json

from quiver.faults import FAULTS, fault_for_error, provider_error_type, safe_upstream
from quiver.proxy import LoadoutProxy, RequestGuard, build_app
from quiver.resilience import RawResponse, ResilienceConfig, UpstreamError
from quiver.streaming import SSEParser

WAIT = 2.0


def fast(**kw):
    base = {"backoff_base_s": 0.001, "first_byte_s": 1.0, "idle_s": 1.0, "total_s": 5.0,
            "backoff_cap_s": 0.001, "rate_limit_base_s": 0.001, "rate_limit_cap_s": 0.001,
            "concurrency_base_s": 0.001, "concurrency_cap_s": 0.001}
    return ResilienceConfig(**{**base, **kw})


async def _noop():
    return None


class Http:
    """Scripted upstream: each call returns (status, headers, chunks) or an exception."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = 0

    async def __call__(self, url, payload, headers, connect_s):
        self.calls += 1
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        status, hdrs, chunks = step

        async def gen():
            for c in chunks:
                if isinstance(c, Exception):
                    raise c
                yield c

        return RawResponse(status, {"content-type": "application/json", **hdrs}, gen(), _noop)


async def asgi(app, path, *, body=b"{}", method="POST", headers=(("content-type", "application/json"),)):
    sent = {"status": None, "headers": {}, "body": b""}
    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": [(k.encode(), v.encode()) for k, v in headers], "http_version": "1.1",
             "scheme": "http", "server": ("127.0.0.1", 8787), "client": ("127.0.0.1", 5555), "root_path": "",
             "asgi": {"version": "3.0"}}
    more = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return more.pop(0) if more else {"type": "http.disconnect"}

    async def send(m):
        if m["type"] == "http.response.start":
            sent["status"] = m["status"]
            sent["headers"] = {k.decode(): v.decode() for k, v in m["headers"]}
        elif m["type"] == "http.response.body":
            sent["body"] += m.get("body", b"")

    async with asyncio.timeout(WAIT):
        await app(scope, receive, send)
    return sent["status"], sent["headers"], sent["body"]


ANTHROPIC = "/v1/messages"
OPENAI = "/v1/chat/completions"
BODY = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}
BODY_OPENAI = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


def _proxy(http, **kw):
    return LoadoutProxy(upstream="https://api.example.com/v1?key=SECRET", openai_upstream="https://api.example.com/v1",
                        http=http, resilience=kw.pop("resilience", fast()), **kw)


def assert_valid(shape, payload):
    """Required provider fields are valid and a quiver fault object is attached."""
    if shape == "anthropic":
        assert payload["type"] == "error"
        assert isinstance(payload["error"]["type"], str) and payload["error"]["type"]
        assert isinstance(payload["error"]["message"], str) and payload["error"]["message"]
    else:
        assert isinstance(payload["error"]["type"], str) and payload["error"]["type"]
        assert isinstance(payload["error"]["message"], str) and payload["error"]["message"]
    assert payload["quiver"]["fault"] in FAULTS
    assert isinstance(payload["quiver"]["retryable"], bool)
    assert "SECRET" not in json.dumps(payload)


# ---------------------------------------------------------------- HTTP error responses


async def test_request_faults_from_bad_json_have_fault_type_in_both_formats():
    app = build_app(_proxy(Http()))
    for path, shape in ((ANTHROPIC, "anthropic"), (OPENAI, "openai")):
        status, _, raw = await asgi(app, path, body=b"{not json")
        body = json.loads(raw)
        assert status == 400
        assert_valid(shape, body)
        assert body["quiver"]["fault"] == "request" and not body["quiver"]["retryable"]
        assert body["error"]["type"] == "invalid_request_error"


async def test_upstream_request_fault_keeps_provider_body_and_adds_fault_type():
    err = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "bad model",
                                                  "details": {"field": "model"}}}).encode()
    for path, shape, body_in in ((ANTHROPIC, "anthropic", BODY), (OPENAI, "openai", BODY_OPENAI)):
        http = Http((400, {}, [err]))
        app = build_app(_proxy(http, resilience=fast(max_attempts=1)))
        status, _, raw = await asgi(app, path, body=json.dumps(body_in).encode())
        out = json.loads(raw)
        assert status == 400
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "request" and out["quiver"]["retryable"] is False
        assert out["error"]["message"] == "bad model"
        if shape == "anthropic":
            assert out["error"]["type"] == "invalid_request_error"
            assert out["error"]["details"] == {"field": "model"}


async def test_no_upstream_is_a_no_upstream_fault_in_both_formats():
    for path, shape in ((ANTHROPIC, "anthropic"), (OPENAI, "openai")):
        proxy = LoadoutProxy(upstream=None if shape == "anthropic" else "https://api.example.com/v1",
                             openai_upstream="https://api.example.com/v1" if shape == "anthropic" else None)
        app = build_app(proxy)
        body_in = BODY if shape == "anthropic" else BODY_OPENAI
        status, _, raw = await asgi(app, path, body=json.dumps(body_in).encode())
        out = json.loads(raw)
        assert status == 404
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "no_upstream" and not out["quiver"]["retryable"]
        assert "upstream" not in out["quiver"]


async def test_unknown_route_is_a_route_fault_in_both_formats():
    app = build_app(_proxy(Http()))
    for path, shape in (("/v1/messages/typo", "anthropic"), ("/v1/chat/completions/typo", "openai")):
        status, _, raw = await asgi(app, path, body=json.dumps(BODY).encode())
        out = json.loads(raw)
        assert status == 404
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "route" and not out["quiver"]["retryable"]
        assert "/" in out["error"]["message"]
    status, _, raw = await asgi(app, "/v1/messages", method="GET", headers=())
    out = json.loads(raw)
    assert status == 405 and out["quiver"]["fault"] == "route" and out["error"]["type"] == "invalid_request_error"


async def test_guard_refusals_are_a_guard_fault_in_both_formats():
    app = build_app(_proxy(Http()), RequestGuard())
    for path, shape in ((ANTHROPIC, "anthropic"), (OPENAI, "openai")):
        status, _, raw = await asgi(app, path, body=json.dumps(BODY).encode(),
                                    headers=(("content-type", "application/json"), ("host", "evil.example")))
        out = json.loads(raw)
        assert status == 403
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "guard" and not out["quiver"]["retryable"]
        status, _, raw = await asgi(app, path, body=json.dumps(BODY).encode(),
                                    headers=(("content-type", "text/plain"),))
        out = json.loads(raw)
        assert status == 415 and out["quiver"]["fault"] == "guard"


async def test_upstream_5xx_shows_sanitized_upstream_and_attempts():
    for path, shape, body_in in ((ANTHROPIC, "anthropic", BODY), (OPENAI, "openai", BODY_OPENAI)):
        http = Http((504, {"retry-after": "1"}, [b"{}"]))
        p = _proxy(http, resilience=fast(max_attempts=1))
        status, headers, raw = await asgi(build_app(p), path, body=json.dumps(body_in).encode())
        out = json.loads(raw)
        assert status == 504
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "upstream_error"
        assert out["quiver"]["retryable"] is True
        # The upstream URL is shown without its query string (which may carry a key).
        assert out["quiver"]["upstream"] == "https://api.example.com/v1"
        assert out["quiver"]["attempts"] == 1
        assert headers.get("retry-after") == "1"


async def test_timeout_connect_fault_maps_to_upstream_timeout():
    for path, shape, body_in, etype in ((ANTHROPIC, "anthropic", BODY, "timeout_error"),
                                        (OPENAI, "openai", BODY_OPENAI, "timeout_error")):
        http = Http(UpstreamError("timeout", "connect: timed out"))
        p = _proxy(http, resilience=fast(max_attempts=2))
        status, _, raw = await asgi(build_app(p), path, body=json.dumps(body_in).encode())
        out = json.loads(raw)
        assert status == 504
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "upstream_timeout" and out["quiver"]["retryable"]
        assert out["quiver"]["attempts"] == 2
        assert out["error"]["type"] == etype


async def test_rate_limit_is_upstream_rate_limit_and_keeps_retry_after():
    for path, shape, body_in in ((ANTHROPIC, "anthropic", BODY), (OPENAI, "openai", BODY_OPENAI)):
        http = Http((429, {"retry-after": "3"}, [b'{"error":{"message":"Rate limit exceeded"}}']))
        p = _proxy(http, resilience=fast(max_attempts=1))
        status, headers, raw = await asgi(build_app(p), path, body=json.dumps(body_in).encode())
        out = json.loads(raw)
        assert status == 429
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "upstream_rate_limit" and out["quiver"]["retryable"]
        assert out["error"]["type"] == "rate_limit_error"
        assert headers.get("retry-after") == "3"


async def test_5xx_is_upstream_error():
    for path, shape, body_in in ((ANTHROPIC, "anthropic", BODY), (OPENAI, "openai", BODY_OPENAI)):
        http = Http((500, {}, [b'{"error":{"message":"boom"}}']))
        p = _proxy(http, resilience=fast(max_attempts=1))
        status, _, raw = await asgi(build_app(p), path, body=json.dumps(body_in).encode())
        out = json.loads(raw)
        assert status == 500
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "upstream_error" and out["quiver"]["retryable"]
        assert out["quiver"]["attempts"] == 1


async def test_circuit_open_is_a_circuit_open_fault():
    for path, shape, body_in in ((ANTHROPIC, "anthropic", BODY), (OPENAI, "openai", BODY_OPENAI)):
        http = Http((500, {}, [b"boom"]))
        p = _proxy(http, resilience=fast(max_attempts=1, breaker_threshold=1, breaker_cooldown_s=30))
        app = build_app(p)
        await asgi(app, path, body=json.dumps(body_in).encode())
        status, headers, raw = await asgi(app, path, body=json.dumps(body_in).encode())
        out = json.loads(raw)
        assert status == 503
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "circuit_open" and out["quiver"]["retryable"]
        assert int(headers.get("retry-after", "0")) >= 1
        assert out["quiver"]["upstream"] == "https://api.example.com/v1"


async def test_quiver_internal_fault_hides_the_exception_detail():
    p = LoadoutProxy(upstream="https://api.example.com/v1", openai_upstream="https://api.example.com/v1",
                     resilience=fast())
    # An internal failure in the proxy's own search loop (not an upstream error).
    async def broken_messages(body, headers=None):
        raise RuntimeError("secret internal detail")

    p.messages = broken_messages
    p.chat_completions = broken_messages
    app = build_app(p)
    for path, shape, body_in in ((ANTHROPIC, "anthropic", BODY), (OPENAI, "openai", BODY_OPENAI)):
        status, _, raw = await asgi(app, path, body=json.dumps(body_in).encode())
        out = json.loads(raw)
        assert status == 502
        assert_valid(shape, out)
        assert out["quiver"]["fault"] == "quiver_internal" and not out["quiver"]["retryable"]
        assert "secret internal detail" not in json.dumps(out)


# ---------------------------------------------------------------- streaming error events


def _a_sse(*events):
    return [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events]


def _a_start():
    return _a_sse({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant",
                                                        "model": "x", "usage": {"input_tokens": 1}}})


def _a_partial():
    return _a_sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Partial"}})


def _o_partial():
    return [f'data: {json.dumps({"id": "c", "model": "m", "choices": [{"index": 0, "delta": {"content": "Partial"}, "finish_reason": None}]})}\n\n'.encode()]


def events_of(texts):
    p = SSEParser()
    out = []
    for t in texts:
        for ev, data in p.feed(t):
            out.append((ev, data if data == "[DONE]" else json.loads(data)))
    return out


async def collect(stream):
    out = []
    async with asyncio.timeout(WAIT * 2):
        async for chunk in stream:
            out.append(chunk)
    return out


def _stream_proxy(http, **kw):
    return LoadoutProxy(upstream="https://api.example.com/v1", openai_upstream="https://api.example.com/v1",
                        http=http, resilience=kw.pop("resilience", fast()), mode="pinned", **kw)


async def test_stream_interrupted_has_fault_type_in_both_formats():
    tools_a = [{"name": "read_file", "description": "Read", "input_schema": {"type": "object"}}]
    http = Http((200, {"content-type": "text/event-stream"},
                 _a_start() + _a_partial() + [ConnectionResetError("reset")]))
    statuses = await collect(_stream_proxy(http).stream_messages(
        {"stream": True, "tools": tools_a, "messages": [{"role": "user", "content": "x"}]}))
    ev = events_of(statuses)
    assert ev[-1][0] == "error"
    out = ev[-1][1]
    assert_valid("anthropic", out)
    assert out["quiver"]["fault"] == "stream_interrupted" and out["quiver"]["retryable"]
    assert "SECRET" not in json.dumps(out)

    tools_o = [{"type": "function", "function": {"name": "read_file", "description": "Read",
                                                  "parameters": {"type": "object"}}}]
    http = Http((200, {"content-type": "text/event-stream"}, _o_partial() + [ConnectionResetError("reset")]))
    statuses = await collect(_stream_proxy(http).stream_chat_completions(
        {"stream": True, "tools": tools_o, "messages": [{"role": "user", "content": "x"}]}))
    ev = events_of(statuses)
    assert ev[-1][1] == "[DONE]"
    out = ev[-2][1]
    assert_valid("openai", out)
    assert out["quiver"]["fault"] == "stream_interrupted" and out["quiver"]["retryable"]


async def test_mid_stream_quiver_internal_fault_in_both_formats():
    tools_a = [{"name": "read_file", "description": "Read", "input_schema": {"type": "object"}}]
    http = Http((200, {"content-type": "text/event-stream"},
                 _a_start() + _a_partial() + [RuntimeError("secret internal detail")]))
    statuses = await collect(_stream_proxy(http).stream_messages(
        {"stream": True, "tools": tools_a, "messages": [{"role": "user", "content": "x"}]}))
    ev = events_of(statuses)
    out = ev[-1][1]
    assert ev[-1][0] == "error"
    assert_valid("anthropic", out)
    assert out["quiver"]["fault"] == "quiver_internal" and not out["quiver"]["retryable"]
    assert "secret internal detail" not in json.dumps(out)

    tools_o = [{"type": "function", "function": {"name": "read_file", "description": "Read",
                                                  "parameters": {"type": "object"}}}]
    http = Http((200, {"content-type": "text/event-stream"},
                 _o_partial() + [RuntimeError("secret internal detail")]))
    statuses = await collect(_stream_proxy(http).stream_chat_completions(
        {"stream": True, "tools": tools_o, "messages": [{"role": "user", "content": "x"}]}))
    ev = events_of(statuses)
    out = ev[-2][1]
    assert_valid("openai", out)
    assert out["quiver"]["fault"] == "quiver_internal" and not out["quiver"]["retryable"]
    assert "secret internal detail" not in json.dumps(out)


async def test_mid_stream_upstream_error_event_keeps_provider_type_and_gets_fault_type():
    tools_a = [{"name": "read_file", "description": "Read", "input_schema": {"type": "object"}}]
    err = _a_sse({"type": "error", "error": {"type": "overloaded_error", "message": "overloaded"}})
    http = Http((200, {"content-type": "text/event-stream"}, _a_start() + _a_partial() + err))
    statuses = await collect(_stream_proxy(http, resilience=fast(max_attempts=1)).stream_messages(
        {"stream": True, "tools": tools_a, "messages": [{"role": "user", "content": "x"}]}))
    out = events_of(statuses)[-1][1]
    assert_valid("anthropic", out)
    assert out["error"]["type"] == "overloaded_error"
    assert out["quiver"]["fault"] == "upstream_error"

    tools_o = [{"type": "function", "function": {"name": "read_file", "description": "Read",
                                                  "parameters": {"type": "object"}}}]
    chunk = {"id": "c", "model": "m", "choices": [{"index": 0, "delta": {"content": "Partial"}, "finish_reason": None}]}
    o_err = [f"data: {json.dumps({'error': {'type': 'server_error', 'message': 'overloaded'}})}\n\n".encode()]
    http = Http((200, {"content-type": "text/event-stream"},
                 [f"data: {json.dumps(chunk)}\n\n".encode()] + o_err))
    statuses = await collect(_stream_proxy(http, resilience=fast(max_attempts=1)).stream_chat_completions(
        {"stream": True, "tools": tools_o, "messages": [{"role": "user", "content": "x"}]}))
    ev = events_of(statuses)
    assert ev[-1][1] == "[DONE]"
    out = ev[-2][1]
    assert_valid("openai", out)
    assert out["error"]["type"] == "server_error"
    assert out["quiver"]["fault"] == "upstream_error"


async def test_stream_rate_limit_event_is_a_retryable_rate_limit_fault_before_and_after_output():
    # Before any output: the HTTP response is 429 with the fault type, not a 400 request fault.
    a_rl = _a_sse({"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})
    o_rl = [f"data: {json.dumps({'error': {'type': 'rate_limit_error', 'message': 'slow down'}})}\n\n".encode()]
    for path, shape, body_in, chunks in (
            (ANTHROPIC, "anthropic", {"stream": True, "messages": [{"role": "user", "content": "x"}]}, a_rl),
            (OPENAI, "openai", {"stream": True, "messages": [{"role": "user", "content": "x"}]}, o_rl)):
        http = Http((200, {"content-type": "text/event-stream"}, chunks))
        app = build_app(_stream_proxy(http, resilience=fast(max_attempts=1)))
        status, _, raw = await asgi(app, path, body=json.dumps(body_in).encode())
        out = json.loads(raw)
        assert status == 429
        assert_valid(shape, out)
        assert out["error"]["type"] == "rate_limit_error"
        assert out["quiver"]["fault"] == "upstream_rate_limit" and out["quiver"]["retryable"]

    # After output: the error event keeps the provider's type and reports the retryable fault.
    tools_a = [{"name": "read_file", "description": "Read", "input_schema": {"type": "object"}}]
    http = Http((200, {"content-type": "text/event-stream"}, _a_start() + _a_partial() + a_rl))
    statuses = await collect(_stream_proxy(http, resilience=fast(max_attempts=1)).stream_messages(
        {"stream": True, "tools": tools_a, "messages": [{"role": "user", "content": "x"}]}))
    out = events_of(statuses)[-1][1]
    assert_valid("anthropic", out)
    assert out["error"]["type"] == "rate_limit_error"
    assert out["quiver"]["fault"] == "upstream_rate_limit" and out["quiver"]["retryable"]

    tools_o = [{"type": "function", "function": {"name": "read_file", "description": "Read",
                                                  "parameters": {"type": "object"}}}]
    http = Http((200, {"content-type": "text/event-stream"}, _o_partial() + o_rl))
    statuses = await collect(_stream_proxy(http, resilience=fast(max_attempts=1)).stream_chat_completions(
        {"stream": True, "tools": tools_o, "messages": [{"role": "user", "content": "x"}]}))
    ev = events_of(statuses)
    out = ev[-2][1]
    assert ev[-1][1] == "[DONE]"
    assert_valid("openai", out)
    assert out["error"]["type"] == "rate_limit_error"
    assert out["quiver"]["fault"] == "upstream_rate_limit" and out["quiver"]["retryable"]


# ---------------------------------------------------------------- helpers


def test_safe_upstream_strips_credentials_and_query():
    assert safe_upstream("https://api.example.com/v1?key=SECRET#frag") == "https://api.example.com/v1"
    assert safe_upstream("https://user:pass@api.example.com/v1") == "https://api.example.com/v1"
    assert safe_upstream("https://[::1]:9000/v1?x=1") == "https://[::1]:9000/v1"
    assert safe_upstream("") == ""


def test_fault_for_error_and_provider_type_mapping():
    assert fault_for_error(UpstreamError("timeout", "x")) == "upstream_timeout"
    assert fault_for_error(UpstreamError("rate_limit", "x")) == "upstream_rate_limit"
    assert fault_for_error(UpstreamError("concurrency", "x")) == "upstream_rate_limit"
    assert fault_for_error(UpstreamError("server", "x")) == "upstream_error"
    assert fault_for_error(UpstreamError("network", "x")) == "upstream_error"
    e = UpstreamError("network", "x")
    e.delivered = True
    assert fault_for_error(e) == "stream_interrupted"
    assert fault_for_error(UpstreamError("circuit_open", "x")) == "circuit_open"
    assert fault_for_error(UpstreamError("client", "x")) == "request"
    assert fault_for_error(UpstreamError("client", "x", fault="no_upstream")) == "no_upstream"
    assert provider_error_type("anthropic", "upstream_timeout", 504) == "timeout_error"
    assert provider_error_type("openai", "upstream_rate_limit", 429) == "rate_limit_error"
    assert provider_error_type("openai", "upstream_error", 503) == "service_unavailable_error"
    assert provider_error_type("openai", "quiver_internal", 502) == "api_error"
    assert provider_error_type("anthropic", "quiver_internal", 502) == "api_error"
    assert provider_error_type("anthropic", "route", 404) == "not_found_error"
    assert provider_error_type("anthropic", "route", 405) == "invalid_request_error"
