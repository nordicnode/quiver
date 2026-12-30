"""Query-aware trimming of tool results in the proxy (HANDOFF item 8a)."""

from __future__ import annotations

import copy
import json
import re

import pytest
from realistic_payloads import all_payloads, estimate_tokens

from quiver.config import ConfigError, load_config
from quiver.demo import demo_records
from quiver.pinned import CALL_TOOL, SEARCH_TOOL, dumps
from quiver.proxy import LoadoutProxy
from quiver.tooltrim import MARKER, trim_messages, trim_tool_result

TASK = "restart the crashed docker container web and tell slack channel C02 it is back"


def _anthropic_tools(init=()):
    return [{"name": r.qualified, "description": r.description, "input_schema": r.input_schema}
            for r in [*demo_records(), *init]]


def _openai_tools(init=()):
    return [{"type": "function", "function": {"name": r.qualified, "description": r.description,
                                              "parameters": r.input_schema}}
            for r in [*demo_records(), *init]]


def _small_anthropic_tools():
    return _anthropic_tools()[:3]


def _small_openai_tools():
    return _openai_tools()[:3]


def _log_text(secret_line: str = "API key sk-default-1234567890") -> str:
    lines = []
    for i in range(400):
        if i == 200:
            lines.append("2026-12-29T10:26:40Z ERROR checkout database connection refused port=5432")
        elif i == 50:
            lines.append(secret_line)
        else:
            lines.append(f"2026-12-29T10:{i // 60 % 60:02d}:{i % 60:02d}Z INFO api-gateway request {i} ok")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- both wire formats


async def test_anthropic_tool_result_is_trimmed_before_forwarding():
    big = _log_text()
    seen = []

    async def upstream(body, headers):
        seen.append(body)
        return {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}

    proxy = LoadoutProxy(transport=upstream, tool_result_budget_chars=1500, trim_tool_results=True)
    history = [
        {"role": "user", "content": "find errors about database connection refused in checkout"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "logs__tail", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": big},
            {"type": "text", "text": "keep this instruction untouched"},
        ]},
    ]
    original = copy.deepcopy(history)
    out = await proxy.messages({"model": "m", "max_tokens": 8, "tools": _small_anthropic_tools(),
                                "messages": history})
    assert out["content"][0]["text"] == "done"
    # The client's history is not mutated and the original still holds the full result.
    assert history == original and history[2]["content"][0]["content"] == big
    sent = seen[0]["messages"]
    result = sent[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "c1"
    assert len(result["content"]) <= 1500 and MARKER in result["content"]
    assert "database connection refused" in result["content"]
    # Non-tool content is untouched.
    assert sent[2]["content"][1] == {"type": "text", "text": "keep this instruction untouched"}
    assert sent[0] == {"role": "user", "content": "find errors about database connection refused in checkout"}
    assert proxy.stats["tool_results_trimmed"] == 1
    assert proxy.stats["tool_result_chars_saved"] == len(big) - len(result["content"])


async def test_openai_tool_message_is_trimmed_before_forwarding():
    big = _log_text()
    seen = []

    async def upstream(body, headers):
        seen.append(body)
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}

    proxy = LoadoutProxy(transport=upstream, tool_result_budget_chars=1500, trim_tool_results=True)
    history = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "find errors about database connection refused in checkout"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "logs__tail", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": big},
    ]
    original = copy.deepcopy(history)
    out = await proxy.chat_completions({"model": "m", "tools": _small_openai_tools(), "messages": history})
    assert out["choices"][0]["message"]["content"] == "ok"
    assert history == original and history[3]["content"] == big
    sent = seen[0]["messages"]
    assert sent[3]["tool_call_id"] == "c1" and sent[3]["role"] == "tool"
    assert len(sent[3]["content"]) <= 1500 and MARKER in sent[3]["content"]
    assert "database connection refused" in sent[3]["content"]
    assert sent[0] == {"role": "system", "content": "You are an agent."}
    assert sent[2]["tool_calls"][0]["function"]["name"] == "logs__tail"


# ---------------------------------------------------------------- cache stability


def _pinned_anthropic_proxy(seen, **kw):
    async def upstream(body, headers):
        seen.append(body)
        n = len(seen)
        if n == 1:
            return {"content": [{"type": "tool_use", "id": "s1", "name": SEARCH_TOOL, "input": {"task": TASK}}],
                    "stop_reason": "tool_use"}
        if n == 2:
            return {"content": [{"type": "tool_use", "id": "u1", "name": CALL_TOOL,
                                 "input": {"name": "docker__restart_container", "arguments": {"container": "web"}}}],
                    "stop_reason": "tool_use"}
        return {"content": [{"type": "text", "text": "Done."}], "stop_reason": "end_turn"}

    return LoadoutProxy(upstream="https://reseller.example.com", transport=upstream, mode="pinned",
                        tool_result_budget_chars=2000, trim_tool_results=True, **kw)


async def test_pinned_replay_is_byte_identical_with_trimmed_history():
    big = _log_text()
    seen = []
    proxy = _pinned_anthropic_proxy(seen)
    body = {"model": "m", "max_tokens": 64, "tools": _anthropic_tools(),
            "messages": [{"role": "user", "content": TASK}]}
    out1 = await proxy.messages(body)
    call = next(b for b in out1["content"] if b["type"] == "tool_use")
    history = body["messages"] + [
        {"role": "assistant", "content": out1["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": big}]},
    ]
    before = len(seen)
    await proxy.messages({**body, "messages": history})
    first = seen[before:]
    await proxy.messages({**body, "messages": history})
    second = seen[before + len(first):]
    assert len(first) == len(second) == 1
    for a, b in zip(first, second, strict=True):
        assert dumps(a) == dumps(b)
    # The upstream saw the trimmed result, and the client's own history still holds the full one.
    assert any(MARKER in dumps(m) for m in first[0]["messages"])
    assert MARKER not in dumps(history) and big in history[-1]["content"][0]["content"]
    # The ledger holds the client-form assistant message untrimmed, so the next turn still hits it.
    assert len(proxy.ledger) >= 1


async def test_pinned_prefix_chain_extends_after_a_trimmed_result():
    big = _log_text()

    async def upstream(body, headers):
        n = len(body["messages"])
        if n <= 2:
            return {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {
                    "name": "docker__restart_container", "arguments": json.dumps({"container": "web"})}}]}}]}
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}

    proxy = LoadoutProxy(transport=upstream, tool_result_budget_chars=1500, trim_tool_results=True)
    seen = []
    inner = proxy.transport

    async def recorder(body, headers):
        seen.append(body)
        return await inner(body, headers)

    proxy.transport = recorder
    msgs = [
        {"role": "user", "content": "restart the crashed docker container web"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "docker__restart_container",
                                                                      "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": big},
    ]
    await proxy.chat_completions({"tools": _openai_tools(), "messages": msgs})
    msgs2 = msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "thanks"}]
    await proxy.chat_completions({"tools": _openai_tools(), "messages": msgs2})
    first, second = seen[0], seen[1]
    assert dumps(second["tools"]) == dumps(first["tools"])
    n = len(first["messages"])
    assert len(second["messages"]) > n
    assert dumps(second["messages"][:n]) == dumps(first["messages"])
    assert MARKER in first["messages"][2]["content"]


async def test_streaming_path_also_forwards_trimmed_history():
    big = _log_text()
    seen = []

    async def upstream(body, headers):
        seen.append(body)
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}

    proxy = LoadoutProxy(transport=upstream, tool_result_budget_chars=1500, trim_tool_results=True)
    msgs = [
        {"role": "user", "content": "find errors about database connection refused in checkout"},
        {"role": "tool", "tool_call_id": "c1", "content": big},
    ]
    chunks = [c async for c in proxy.stream_chat_completions(
        {"model": "m", "tools": _small_openai_tools(), "messages": msgs, "stream": True})]
    assert chunks and len(seen) == 1
    assert MARKER in seen[0]["messages"][1]["content"]
    assert len(seen[0]["messages"][1]["content"]) <= 1500


# ---------------------------------------------------------------- marker correctness


def test_trimmed_log_keeps_head_tail_relevant_line_and_says_what_was_omitted():
    text = _log_text()
    query = "database connection refused error in checkout"
    out = trim_tool_result(text, query, 1200)
    assert len(out) <= 1200
    assert out.startswith(text.splitlines()[0])
    assert out.rstrip().endswith(text.splitlines()[-1])
    assert "database connection refused" in out
    markers = re.findall(r"\[quiver: tool result trimmed; (\d+) of ([\d,]+) lines \(([\d,]+) chars\) omitted; "
                         r"([\d,]+) chars original, budget ([\d,]+)\]", out)
    assert markers
    orig_lines = text.splitlines()
    kept = sum(1 for line in orig_lines if line in out)
    assert sum(int(n) for n, *_ in markers) == len(orig_lines) - kept
    # Every gap marker names the total, so the model can still answer \"how many lines\".
    assert {int(m[1].replace(",", "")) for m in markers} == {len(orig_lines)}


def test_trimmed_json_stays_valid_and_marks_omitted_items():
    items = [{"id": f"ORD-{i:04d}", "note": "x" * 80, "kind": "gizmo" if i == 50 else "widget"}
             for i in range(100)]
    text = json.dumps({"data": items, "total": 100}, indent=2)
    out = trim_tool_result(text, "what happened to gizmo order ORD-0050", 1500)
    assert len(out) <= 1500
    parsed = json.loads(out)
    assert parsed["total"] == 100
    data = [x for x in parsed["data"] if isinstance(x, dict)]
    assert any(x.get("id") == "ORD-0050" for x in data)
    assert any(x.get("id") == "ORD-0000" for x in data)
    assert any("items omitted" in x for x in parsed["data"] if isinstance(x, str))
    assert any("chars omitted" in v for v in parsed.values() if isinstance(v, str))


def test_budget_is_never_exceeded_even_when_tiny():
    text = _log_text()
    for budget in (1, 10, 50, 200, 1000):
        out = trim_tool_result(text, "database connection refused", budget)
        assert len(out) <= budget


# ---------------------------------------------------------------- no-op below budget


def test_small_results_and_non_tool_messages_are_untouched():
    small = "ok: 42"
    messages = [
        {"role": "user", "content": "what is the answer"},
        {"role": "assistant", "content": [{"type": "text", "text": "x" * 5000}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": small}]},
    ]
    for shape in ("anthropic", "openai"):
        out = trim_messages(messages, shape, 200)
        assert out is messages
    # A large assistant message is not a tool result and is left alone.
    out = trim_messages([{"role": "assistant", "content": "x" * 5000}], "openai", 200)
    assert out[0]["content"] == "x" * 5000
    assert trim_tool_result(small, "anything", 200) == small
    assert trim_tool_result("x" * 200, "anything", 200) == "x" * 200


def test_trimming_can_be_turned_off_and_honours_budget():
    big = _log_text()
    msgs = [{"role": "user", "content": "database connection refused"},
            {"role": "tool", "tool_call_id": "c1", "content": big}]
    assert trim_messages(msgs, "openai", 0) is msgs
    assert trim_messages(msgs, "openai", 100_000) is msgs
    trimmed = trim_messages(msgs, "openai", 2_000)
    assert trimmed is not msgs and len(trimmed[1]["content"]) <= 2_000


async def test_proxy_trim_can_be_disabled_and_below_budget_is_a_noop():
    big = _log_text()
    seen = []

    async def upstream(body, headers):
        seen.append(body)
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}

    msgs = [{"role": "user", "content": "database connection refused"},
            {"role": "tool", "tool_call_id": "c1", "content": big}]
    off = LoadoutProxy(transport=upstream, trim_tool_results=False)
    await off.chat_completions({"tools": _small_openai_tools(), "messages": msgs})
    assert seen[-1]["messages"][1]["content"] == big
    assert off.stats["tool_results_trimmed"] == 0
    large_budget = LoadoutProxy(transport=upstream, tool_result_budget_chars=10_000_000,
                                trim_tool_results=True)
    await large_budget.chat_completions({"tools": _small_openai_tools(), "messages": msgs})
    assert seen[-1]["messages"][1]["content"] == big
    assert large_budget.stats["tool_results_trimmed"] == 0


# ---------------------------------------------------------------- query relevance


def test_relevance_follows_the_user_query():
    text = json.dumps({"data": [{"id": f"ORD-{i:04d}", "status": "paid", "note": "monthly renewal " * 6,
                                 "error": "payment gateway timeout" if i == 73 else None,
                                 "reason": "card declined insufficient funds" if i == 10 else None}
                                for i in range(100)]}, indent=2)
    a = trim_tool_result(text, "why did payment gateway timeout happen for ORD-0073", 2000)
    b = trim_tool_result(text, "why was card declined for insufficient funds order ORD-0010", 2000)
    assert "ORD-0073" in a and "ORD-0010" not in a
    assert "ORD-0010" in b and "ORD-0073" not in b
    # The same query and budget always produce the same bytes.
    assert a == trim_tool_result(text, "why did payment gateway timeout happen for ORD-0073", 2000)


def test_query_is_the_user_text_before_the_result_so_later_turns_do_not_change_it():
    big = _log_text()
    first = [
        {"role": "user", "content": "find errors about database connection refused in checkout"},
        {"role": "tool", "tool_call_id": "c1", "content": big},
    ]
    later = first + [{"role": "user", "content": "now show unrelated billing history"}]
    out1 = trim_messages(first, "openai", 1500)
    out2 = trim_messages(later, "openai", 1500)
    assert out1[1]["content"] == out2[1]["content"]


def test_html_and_table_keep_the_relevant_section():
    for payload in all_payloads():
        out = trim_tool_result(payload.text, payload.query, 6000)
        assert len(out) <= 6000, payload.name
        assert payload.needle in out, payload.name
        assert MARKER in out or "omitted" in out, payload.name


# ---------------------------------------------------------------- secrets


def test_unrelated_secret_line_in_omitted_region_is_not_included():
    canary = "sk-live-canary-9f8e7d6c5b4a"
    text = _log_text(secret_line=f"DEBUG loaded key {canary} for tenant acme")
    out = trim_tool_result(text, "database connection refused error in checkout", 1200)
    assert "database connection refused" in out
    assert canary not in out
    # Even when no line matches, the trim never copies anything but text from the original.
    out2 = trim_tool_result(text, "zzz nomatch qqq", 600)
    assert canary not in out2
    # The proxy's stats never carry result content.
    stats = {}
    msgs = [{"role": "user", "content": "database connection refused"},
            {"role": "tool", "tool_call_id": "c1", "content": text}]
    trimmed = trim_messages(msgs, "openai", 1200, stats)
    assert canary not in json.dumps(stats) and canary not in json.dumps(trimmed)


# ---------------------------------------------------------------- configuration


def test_proxy_config_and_cli_options(tmp_path):
    p = tmp_path / "q.yaml"
    p.write_text("proxy:\n  openai_upstream: https://x.example/v1\n"
                 "  tool_result_budget_chars: 2000\n")
    cfg = load_config(p)
    assert cfg.proxy.trim_tool_results is False and cfg.proxy.tool_result_budget_chars == 2000
    p.write_text("proxy:\n  trim_tool_results: true\n  tool_result_budget_chars: 2000\n")
    cfg = load_config(p)
    assert cfg.proxy.trim_tool_results is True
    p.write_text("proxy:\n  tool_result_budget_chars: 0\n")
    with pytest.raises(ConfigError, match="tool_result_budget_chars"):
        load_config(p)
    p.write_text("proxy:\n  trim_tool_results: maybe\n")
    with pytest.raises(ConfigError, match="trim_tool_results"):
        load_config(p)

    from quiver import cli

    seen = {}

    def fake(args):
        seen["trim"] = args.trim_tool_results
        seen["budget"] = args.tool_result_budget_chars

    orig = cli.cmd_proxy
    cli.cmd_proxy = fake
    try:
        cli.main(["proxy", "--no-trim-tool-results", "--tool-result-budget-chars", "1234"])
    finally:
        cli.cmd_proxy = orig
    assert seen == {"trim": False, "budget": 1234}
    cli.cmd_proxy = fake
    try:
        cli.main(["proxy"])
    finally:
        cli.cmd_proxy = orig
    assert seen == {"trim": None, "budget": None}  # unset: config/default decides


# ---------------------------------------------------------------- realistic payload savings


def test_realistic_payloads_are_trimmed_and_keep_the_answer():
    total_before = total_after = 0
    for payload in all_payloads():
        out = trim_tool_result(payload.text, payload.query, 8000)
        assert len(out) <= 8000, payload.name
        assert payload.needle in out, payload.name
        assert "omitted" in out, payload.name
        total_before += len(payload.text)
        total_after += len(out)
    assert total_before > 300_000
    assert total_after < total_before * 0.1
    assert estimate_tokens("x" * total_before) > 50_000


# ---------------------------------------------------------------- review fixes (round 1)


def test_many_matching_lines_trim_quickly():
    """Hundreds of matching lines used to trigger a quadratic membership scan."""
    import time

    text = "\n".join(f"2026-12-29 ERROR something failed line {i} with extra padding text here"
                     for i in range(15_000))
    start = time.monotonic()
    out = trim_tool_result(text, "error failed", 1500)
    assert len(out) <= 1500
    assert time.monotonic() - start < 5.0


def test_deeply_nested_json_falls_back_to_text_instead_of_raising():
    deep = "[" * 5000 + "]" * 5000
    out = trim_tool_result(deep, "anything", 500)
    assert len(out) <= 500 and "omitted" in out
    # Parseable nesting beyond the trimmer's depth bound still gives valid JSON within budget.
    node: object = 1
    for _ in range(300):
        node = [node, "padding " * 20]
    out = trim_tool_result(json.dumps(node), "padding", 500)
    assert len(out) <= 500
    assert isinstance(json.loads(out), list)


def test_multi_part_tool_result_shares_the_budget_without_leaking_zero_parts():
    big = "x" * 5000
    messages = [{"role": "user", "content": "query"},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [
                    {"type": "text", "text": big}, {"type": "text", "text": "y" * 5000}]}]}]
    for budget in (1, 2, 10, 300, 1500):
        out = trim_messages(messages, "anthropic", budget)
        parts = out[1]["content"][0]["content"]
        total = sum(len(p["text"]) for p in parts)
        assert total <= budget, (budget, total)
    # Same for an OpenAI tool message whose content is a part list.
    openai_msgs = [{"role": "user", "content": "query"},
                   {"role": "tool", "tool_call_id": "a", "content": [
                       {"type": "text", "text": big}, {"type": "text", "text": "y" * 5000}]}]
    out = trim_messages(openai_msgs, "openai", 100)
    assert sum(len(p["text"]) for p in out[1]["content"]) <= 100


# ---------------------------------------------------------------- opt-in default and totals


async def test_trimming_is_off_by_default():
    big = _log_text()
    seen = []

    async def upstream(body, headers):
        seen.append(body)
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}

    proxy = LoadoutProxy(transport=upstream, tool_result_budget_chars=1500)
    assert proxy.trim_tool_results is False
    msgs = [{"role": "user", "content": "database connection refused"},
            {"role": "tool", "tool_call_id": "c1", "content": big}]
    await proxy.chat_completions({"tools": _small_openai_tools(), "messages": msgs})
    assert seen[-1]["messages"][1]["content"] == big
    assert proxy.stats["tool_results_trimmed"] == 0
    from quiver.config import Config

    assert Config().proxy.trim_tool_results is False


def test_chunk_and_list_markers_state_totals():
    # A single huge line is split into chunks: the marker says "K of N chunks".
    html = "".join(f"<div>product {i} description text</div>" for i in range(400))
    out = trim_tool_result(html, "product 250 description", 600)
    assert len(out) <= 600
    chunks = re.findall(r"(\d+) of ([\d,]+) chunks \(([\d,]+) chars\) omitted", out)
    assert chunks and "product 250 description" in out
    assert len({c[1] for c in chunks}) == 1
    # A JSON list: the marker says "K of N items omitted".
    items = [f"line item number {i}" for i in range(160)]
    out = trim_tool_result(json.dumps(items), "item 77", 400)
    assert re.search(r"\d+ of 160 items omitted", out), out


# ---------------------------------------------------------------- answer accuracy on fixtures


async def test_realistic_payloads_answer_survives_trimming():
    """Task-level check on the realistic fixtures: for each question, a stub model answers from
    the tool result it is sent. The untrimmed and the trimmed (default 8000-char budget)
    requests both yield the right answer; the trimmed request is far smaller; a follow-up
    turn after the answer still succeeds."""
    for payload in all_payloads():
        outcomes = {}
        for trim in (False, True):
            seen = []

            async def upstream(body, headers, payload=payload, seen=seen):
                seen.append(body)
                text = ""
                for m in reversed(body["messages"]):
                    if m.get("role") == "tool":
                        c = m.get("content")
                        text = c if isinstance(c, str) else "".join(
                            p.get("text", "") for p in (c or []) if isinstance(p, dict))
                        break
                answer = payload.answer if payload.answer in text else "NOT FOUND"
                return {"choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": answer}}]}

            proxy = LoadoutProxy(transport=upstream, trim_tool_results=trim)
            msgs = [
                {"role": "user", "content": payload.query},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                 "function": {"name": "fetch_data", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": payload.text},
            ]
            out = await proxy.chat_completions({"tools": _small_openai_tools(), "messages": msgs})
            answer = out["choices"][0]["message"]["content"]
            sent = seen[0]["messages"][2]["content"]
            # A follow-up turn with the answer appended still succeeds and keeps the answer.
            follow = msgs + [{"role": "assistant", "content": answer}, {"role": "user", "content": "summarize"}]
            out2 = await proxy.chat_completions({"tools": _small_openai_tools(), "messages": follow})
            assert out2["choices"][0]["message"]["content"] == payload.answer
            outcomes[trim] = (answer, len(sent))
            if not trim:
                assert sent == payload.text
        assert outcomes[False][0] == payload.answer, payload.name
        assert outcomes[True][0] == payload.answer, payload.name
        assert outcomes[True][1] <= 8000 < outcomes[False][1], payload.name
