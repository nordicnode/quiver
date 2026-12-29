"""Auto mode finds out whether an upstream honours deferred loading by trying it, falls back to
pinned for that same request when it does not, and remembers the answer. Fake upstreams over a
fake HTTP layer (no network): one that supports native, one that rejects the fields with a 4xx,
one that silently ignores them. The client never sees the failed try."""

import json

import pytest

from quiver.cli import NO_UPSTREAM, main, proxy_upstreams
from quiver.config import load_config
from quiver.demo import demo_records
from quiver.pinned import CALL_TOOL, SEARCH_TOOL
from quiver.proxy import CapabilityCache, LoadoutProxy, build_app
from quiver.resilience import RawResponse, ResilienceConfig, UpstreamError
from quiver.streaming import message_events, sse_text

URL = "https://models.example.com/anthropic"
TASK = "restart the crashed docker container web"
RESTART = "docker__restart_container"
REJECTION = {"type": "error", "error": {"type": "invalid_request_error",
                                        "message": "tools.4.defer_loading: Extra inputs are not permitted"}}


def tools():
    return [{"name": r.qualified, "description": r.description, "input_schema": r.input_schema} for r in demo_records()]


def request(stream=False):
    body = {"model": "some-model", "max_tokens": 256, "tools": tools(),
            "messages": [{"role": "user", "content": TASK}]}
    return {**body, "stream": True} if stream else body


def _blocks(body):
    return [b for m in body["messages"] if isinstance(m.get("content"), list) for b in m["content"]
            if isinstance(b, dict)]


def is_native(body):
    """Whether a request uses deferred loading (defer_loading or tool_reference)."""
    refs = [c for b in _blocks(body) if b.get("type") == "tool_result" and isinstance(b.get("content"), list)
            for c in b["content"] if c.get("type") == "tool_reference"]
    return bool(refs) or any(t.get("defer_loading") for t in body["tools"])


def model(behaviour):
    """A scripted Anthropic-format upstream and the model behind it.

    supports: honours defer_loading; searches, then calls a tool its search loaded.
    rejects: answers any request using deferred loading with a 400.
    ignores: accepts defer_loading but shows the model every tool anyway, so the model calls
             one it was never given by a search.
    Without deferred loading (pinned), the model searches and runs the tool via quiver_call.
    """

    def respond(body):
        native = is_native(body)
        if behaviour == "rejects" and native:
            return 400, REJECTION
        last = body["messages"][-1]["content"]
        results = [b for b in last if isinstance(b, dict) and b.get("type") == "tool_result"] \
            if isinstance(last, list) else []
        if not results:
            if behaviour == "ignores" and native:
                call = {"type": "tool_use", "id": "d1", "name": RESTART, "input": {"container": "web"}}
            else:
                call = {"type": "tool_use", "id": "s1", "name": SEARCH_TOOL, "input": {"task": TASK}}
            return 200, {"content": [call], "stop_reason": "tool_use"}
        found = results[0]["content"]
        if isinstance(found, list):  # tool_reference blocks: the tools are loaded natively
            assert RESTART in [c["tool_name"] for c in found]
            call = {"type": "tool_use", "id": "c1", "name": RESTART, "input": {"container": "web"}}
        else:  # pinned: schemas as text, run through the dispatcher
            assert RESTART in found
            call = {"type": "tool_use", "id": "c1", "name": CALL_TOOL,
                    "input": {"name": RESTART, "arguments": {"container": "web"}}}
        return 200, {"content": [call], "stop_reason": "tool_use"}

    return respond


class Http:
    """Fake HTTP layer: every request is answered by ``respond(body)`` as a real stream."""

    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    async def __call__(self, url, payload, headers, connect_s):
        body = json.loads(payload)
        self.calls.append(body)
        status, out = self.respond(body)
        if status != 200:
            chunks, ctype = [json.dumps(out).encode()], "application/json"
        else:
            msg = {"id": f"msg_{len(self.calls)}", "type": "message", "role": "assistant", "model": "m",
                   "usage": {"input_tokens": 10, "output_tokens": 3}, **out}
            chunks, ctype = [sse_text(e, d).encode() for e, d in message_events("anthropic", msg)], "text/event-stream"

        async def gen():
            for c in chunks:
                yield c

        async def close():
            pass

        return RawResponse(status, {"content-type": ctype}, gen(), close)

    @property
    def native_calls(self):
        return sum(is_native(b) for b in self.calls)


def proxy(http, **kw):
    fast = ResilienceConfig(backoff_base_s=0.001, first_byte_s=1.0, idle_s=1.0, total_s=5.0)
    return LoadoutProxy(upstream=URL, http=http, resilience=fast, **kw)


def assert_real_call(out):
    calls = [b for b in out["content"] if b.get("type") == "tool_use"]
    assert [(c["name"], c["input"]) for c in calls] == [(RESTART, {"container": "web"})]


async def stream_message(p, body):
    """The streamed answer, put back together the way a client would read it."""
    events = []
    async for chunk in p.stream_messages(body):
        for block in chunk.strip().split("\n\n"):
            lines = dict(line.split(": ", 1) for line in block.splitlines())
            events.append((lines["event"], json.loads(lines["data"])))
    assert [e for e, _ in events].count("message_start") == 1
    assert "error" not in [e for e, _ in events]
    content, args = [], {}
    for event, data in events:
        if event == "content_block_start":
            content.append(dict(data["content_block"]))
            args[data["index"]] = ""
        elif event == "content_block_delta" and data["delta"]["type"] == "input_json_delta":
            args[data["index"]] += data["delta"]["partial_json"]
    for i, b in enumerate(content):
        if b["type"] == "tool_use":
            b["input"] = json.loads(args[i] or "{}")
    return {"content": content}


# ---------------------------------------------------------------- the three upstreams


async def test_upstream_that_supports_native_is_used_natively_and_remembered():
    http = Http(model("supports"))
    p = proxy(http)
    assert p.mode == "auto"
    assert_real_call(await p.messages(request()))
    assert http.native_calls == len(http.calls) == 2  # search, then the loaded tool
    assert p.mode_for("anthropic", "some-model") == "native"
    assert_real_call(await p.messages(request()))
    assert p.stats["native_probes"] == 1 and p.stats["native_fallbacks"] == 0


async def test_upstream_that_rejects_the_fields_falls_back_to_pinned_unseen():
    http = Http(model("rejects"))
    p = proxy(http)
    out = await p.messages(request())  # no exception: the 400 never reaches the client
    assert_real_call(out)
    assert http.native_calls == 1  # the one rejected try
    assert p.mode_for("anthropic", "some-model") == "pinned"
    before = len(http.calls)
    assert_real_call(await p.messages(request()))
    assert not any(is_native(b) for b in http.calls[before:])  # remembered: no second try
    assert p.stats["native_fallbacks"] == 1


async def test_upstream_that_ignores_the_fields_falls_back_to_pinned_unseen():
    http = Http(model("ignores"))
    p = proxy(http)
    assert_real_call(await p.messages(request()))
    assert http.native_calls == 1
    assert [t["name"] for t in http.calls[-1]["tools"]][:2] == [SEARCH_TOOL, CALL_TOOL]  # answered pinned
    assert p.mode_for("anthropic", "some-model") == "pinned"
    assert "no search loaded" in p.capabilities._entries[CapabilityCache.key(URL, "some-model")]["why"]


async def test_capability_is_per_model():
    p = proxy(Http(model("rejects")))
    await p.messages(request())
    assert p.mode_for("anthropic", "some-model") == "pinned"
    assert p.mode_for("anthropic", "other-model") == "auto"


async def test_a_request_the_upstream_refuses_in_any_mode_is_not_blamed_on_native():
    http = Http(lambda body: (401, {"type": "error", "error": {"type": "authentication_error",
                                                               "message": "invalid x-api-key"}}))
    p = proxy(http)
    with pytest.raises(UpstreamError) as e:
        await p.messages(request())
    assert e.value.status == 401 and "invalid x-api-key" in str(e.value)
    assert p.mode_for("anthropic", "some-model") == "auto"  # nothing learned


async def test_forced_modes_never_probe():
    http = Http(model("rejects"))
    p = proxy(http, mode="pinned")
    assert_real_call(await p.messages(request()))
    assert http.native_calls == 0 and p.stats["native_probes"] == 0
    with pytest.raises(UpstreamError):  # forced native: the rejection is the client's to see
        await proxy(Http(model("rejects")), mode="native").messages(request())


# ---------------------------------------------------------------- streaming


@pytest.mark.parametrize("behaviour,learned", [("supports", "native"), ("rejects", "pinned"),
                                                ("ignores", "pinned")])
async def test_streamed_probe_shows_the_client_one_clean_answer(behaviour, learned):
    http = Http(model(behaviour))
    p = proxy(http)
    assert_real_call(await stream_message(p, request(stream=True)))
    assert p.mode_for("anthropic", "some-model") == learned
    n = len(http.calls)
    assert_real_call(await stream_message(p, request(stream=True)))  # now live, no probe
    assert p.stats["native_probes"] == 1
    assert all(is_native(b) == (learned == "native") for b in http.calls[n:])


# ---------------------------------------------------------------- the persisted cache


async def test_capability_survives_a_restart(tmp_path):
    path = tmp_path / "quiver" / "upstreams.json"
    p = proxy(Http(model("rejects")), capabilities=CapabilityCache(path))
    await p.messages(request())
    assert json.loads(path.read_text())[f"{URL} some-model"]["native"] is False
    http = Http(model("rejects"))
    again = proxy(http, capabilities=CapabilityCache(path))
    assert again.mode_for("anthropic", "some-model") == "pinned"
    assert_real_call(await again.messages(request()))
    assert http.native_calls == 0


def test_capability_cache_expires_and_tolerates_a_bad_file(tmp_path):
    now = [1000.0]
    path = tmp_path / "upstreams.json"
    c = CapabilityCache(path, ttl_s=60, clock=lambda: now[0])
    c.put(URL, "m", True, "test")
    assert CapabilityCache(path, ttl_s=60, clock=lambda: now[0]).get(URL, "m") is True
    now[0] += 61
    assert c.get(URL, "m") is None  # old news: try again
    path.write_text("{not json")
    assert CapabilityCache(path).get(URL, "m") is None
    assert CapabilityCache(None).get(URL, "m") is None


# ---------------------------------------------------------------- no default upstream


async def asgi_post(app, path, body):
    sent = []
    payload = json.dumps(body).encode()
    scope = {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": [(b"content-type", b"application/json")], "http_version": "1.1", "scheme": "http",
             "server": ("test", 80), "client": ("test", 1), "root_path": ""}
    messages = [{"type": "http.request", "body": payload, "more_body": False}]

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(msg):
        sent.append(msg)

    await app(scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    data = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, json.loads(data)


async def test_routes_without_an_upstream_answer_with_a_clear_404(monkeypatch):
    monkeypatch.delenv("QUIVER_UPSTREAM", raising=False)
    monkeypatch.delenv("QUIVER_OPENAI_UPSTREAM", raising=False)
    app = build_app(LoadoutProxy(upstream=URL))
    status, body = await asgi_post(app, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
    assert status == 404 and "--openai-upstream" in body["error"]["message"]
    status, body = await asgi_post(app, "/v1/chat/completions",
                                   {"stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert status == 404 and body["error"]["code"] == "no_upstream"
    app = build_app(LoadoutProxy(openai_upstream="https://api.example.com/v1"))
    status, body = await asgi_post(app, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}]})
    assert status == 404 and body["error"]["type"] == "not_found_error" and "--upstream" in body["error"]["message"]


def test_proxy_command_without_an_upstream_exits_with_an_example(monkeypatch, tmp_path):
    monkeypatch.delenv("QUIVER_UPSTREAM", raising=False)
    monkeypatch.delenv("QUIVER_OPENAI_UPSTREAM", raising=False)
    monkeypatch.chdir(tmp_path)  # no quiver.yaml here
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(SystemExit) as e:
        main(["proxy"])
    assert e.value.code == NO_UPSTREAM and "--openai-upstream https://" in NO_UPSTREAM
    assert "\n" not in NO_UPSTREAM


def test_upstream_precedence_flag_then_env_then_yaml(monkeypatch, tmp_path):
    cfg_file = tmp_path / "quiver.yaml"
    cfg_file.write_text("proxy:\n  upstream: https://yaml.example\n  openai_upstream: https://yaml.example/v1\n"
                        "  mode: pinned\n")
    cfg = load_config(cfg_file)
    assert cfg.proxy.mode == "pinned"

    class Args:
        upstream = None
        openai_upstream = None

    monkeypatch.delenv("QUIVER_UPSTREAM", raising=False)
    monkeypatch.setenv("QUIVER_OPENAI_UPSTREAM", "https://env.example/v1")
    args = Args()
    assert proxy_upstreams(args, cfg) == ("https://yaml.example", "https://env.example/v1")
    args.openai_upstream = "https://flag.example/v1"
    assert proxy_upstreams(args, cfg) == ("https://yaml.example", "https://flag.example/v1")
    cfg_file.write_text("proxy:\n  upstrem: https://typo.example\n")
    with pytest.raises(ValueError, match="upstrem"):
        load_config(cfg_file)


def _run_proxy_command(monkeypatch, tmp_path, argv):
    """Run ``quiver proxy`` up to the point it would serve; returns (proxy, guard)."""
    import uvicorn

    import quiver.proxy as qp

    monkeypatch.delenv("QUIVER_UPSTREAM", raising=False)
    monkeypatch.delenv("QUIVER_OPENAI_UPSTREAM", raising=False)
    monkeypatch.chdir(tmp_path)
    built = {}
    real_build_app = qp.build_app

    def build_app(proxy, guard=None):
        built["proxy"], built["guard"] = proxy, guard
        return real_build_app(proxy, guard)

    monkeypatch.setattr(qp, "build_app", build_app)
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: built.setdefault("served", True))
    main(["proxy", "--openai-upstream", "https://api.example.com/v1", "--capability-cache", "", *argv])
    assert built["served"]
    return built["proxy"], built["guard"]


def test_proxy_command_without_fastembed_falls_back_to_keyword_search(monkeypatch, tmp_path, caplog):
    import builtins

    real_import = builtins.__import__

    def no_fastembed(name, *a, **k):
        if name.split(".")[0] == "fastembed":
            raise ImportError("No module named 'fastembed'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_fastembed)
    with caplog.at_level("WARNING"):
        proxy, _ = _run_proxy_command(monkeypatch, tmp_path, ["--dense", "snowflake/snowflake-arctic-embed-m"])
    notices = [r.getMessage() for r in caplog.records if "fastembed" in r.getMessage()]
    assert len(notices) == 1 and "BM25" in notices[0] and "\n" not in notices[0]
    retr = proxy.index._factory()
    assert retr.dense is None and retr.mode == "bm25"


def test_proxy_command_passes_allowed_origins_and_hosts(monkeypatch, tmp_path):
    _, guard = _run_proxy_command(monkeypatch, tmp_path, ["--dense", "", "--allow-origin", "https://mine.example",
                                                          "--allow-host", "quiver.lan", "--host", "box.local"])
    assert guard.allowed_origins == {"https://mine.example"}
    assert {"quiver.lan", "box.local"} <= guard.allowed_hosts
    assert guard.refusal("POST", {"host": "box.local:8787", "content-type": "application/json"}) is None


def test_proxy_uses_the_example_requests_quiver_expand_wrote(monkeypatch, tmp_path):
    """The proxy indexes tools with the same cached example requests the gateway uses (#15)."""
    import json as _json

    from quiver.catalog import ToolRecord

    home = tmp_path / "home"
    home.mkdir()
    rec = ToolRecord(server="slack", name="post_message", description="Post a message.", input_schema={})
    (home / "expansions.json").write_text(_json.dumps({f"{rec.qualified}:x": ["announce it in the team channel"]}))
    monkeypatch.setenv("QUIVER_HOME", str(home))
    proxy, _ = _run_proxy_command(monkeypatch, tmp_path, ["--dense", ""])
    records = [rec]
    proxy.index._enrich(records)
    assert records[0].expansions == ["announce it in the team channel"]
