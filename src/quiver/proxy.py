"""Model proxy: Quiver's tool search inside the model API itself.

Point any Anthropic-format client (Claude Code, many SDKs and agent apps) at this proxy
instead of a model endpoint. The proxy forwards to an upstream Anthropic-format endpoint
(by default DeepSeek's) and, on the way through:

1. marks every tool in the request as ``defer_loading: true`` except a small core set, and
   adds one ``quiver_search_tools`` tool, so the model starts with a tiny prompt;
2. when the model calls ``quiver_search_tools``, the proxy answers it itself: the Quiver
   planner picks the tools for the whole task from the request's own tool list, and the
   proxy returns them as ``tool_reference`` blocks, which load them natively;
3. repeats until the model's answer is not a search call, then hands that answer (a normal
   tool call or text) back to the client.

Loading is append-only, which is exactly what DeepSeek's deferred loading needs to keep its
prompt cache valid. The client never sees the search turns, so nothing on its side changes.

Run: ``quiver proxy --port 8787`` then set ``ANTHROPIC_BASE_URL=http://127.0.0.1:8787``.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from typing import Any

from quiver.catalog import Catalog, ToolRecord
from quiver.planner import Planner
from quiver.retrieval.hybrid import HybridRetriever

log = logging.getLogger(__name__)

SEARCH_TOOL = "quiver_search_tools"
MAX_SEARCH_ROUNDS = 4
DEFAULT_UPSTREAM = "https://api.deepseek.com/anthropic"


def _record(tool: dict[str, Any]) -> ToolRecord:
    return ToolRecord(
        server="client",
        name=tool["name"],
        description=tool.get("description", "") or "",
        input_schema=tool.get("input_schema") or {"type": "object", "properties": {}},
    )


class ToolIndex:
    """A planner over one request's tool list, cached by the list's names and descriptions."""

    def __init__(self, retriever_factory=HybridRetriever) -> None:
        self._factory = retriever_factory
        self._cache: dict[int, tuple[Catalog, Planner, dict[str, str]]] = {}

    def planner_for(self, tools: list[dict[str, Any]]) -> tuple[Planner, dict[str, str]]:
        key = hash(tuple((t.get("name"), t.get("description", "")) for t in tools))
        hit = self._cache.get(key)
        if hit:
            return hit[1], hit[2]
        cat = Catalog()
        by_q: dict[str, str] = {}
        for t in tools:
            rec = _record(t)
            cat.add(rec)
            by_q[rec.qualified] = t["name"]
        retr = self._factory()
        retr.build(list(cat))
        planner = Planner(cat, retr)
        if len(self._cache) > 32:
            self._cache.clear()
        self._cache[key] = (cat, planner, by_q)
        return planner, by_q


def _task_text(messages: list[dict[str, Any]]) -> str:
    """The latest user words, for when the model's search query is too thin."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            return c
        texts = [b.get("text", "") for b in c or [] if isinstance(b, dict) and b.get("type") == "text"]
        if texts:
            return " ".join(texts)
    return ""


class LoadoutProxy:
    def __init__(
        self,
        upstream: str | None = None,
        api_key: str | None = None,
        core: list[str] | None = None,
        max_tools: int = 8,
        defer_threshold: int = 12,
        retriever_factory=HybridRetriever,
        transport=None,
        mode: str = "auto",
    ) -> None:
        self.upstream = (upstream or os.environ.get("QUIVER_UPSTREAM", DEFAULT_UPSTREAM)).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("QUIVER_UPSTREAM_KEY", "")
        self.core = set(core or [])
        self.max_tools = max_tools
        self.defer_threshold = defer_threshold
        self.index = ToolIndex(retriever_factory)
        self.transport = transport  # for tests: an async callable(body, headers) -> dict
        self.stats = {"requests": 0, "searches": 0, "deferred_tools": 0}
        # native: mark tools defer_loading and load with tool_reference (DeepSeek, Anthropic).
        # inline: for endpoints that ignore defer_loading (they bill every tool anyway), send
        #   only the search tool plus what has been loaded, and add loads to the list.
        self.mode = mode if mode in ("native", "inline") else (
            "native" if "deepseek" in self.upstream or "anthropic.com" in self.upstream else "inline")
        self._loaded: dict[str, list[str]] = {}  # conversation key -> loaded tool names, in order

    def rewrite(self, body: dict[str, Any]) -> dict[str, Any]:
        """Defer all but the core tools and add the search tool. Small tool lists pass through."""
        tools = body.get("tools") or []
        if len(tools) < self.defer_threshold or any(t.get("name") == SEARCH_TOOL for t in tools):
            return body
        out = copy.deepcopy(body)
        names = ", ".join(t["name"] for t in tools[:400])
        new_tools = []
        for t in out["tools"]:
            if "type" in t and t.get("type") not in ("custom", None):  # server tools pass through
                new_tools.append(t)
                continue
            if t["name"] not in self.core:
                t["defer_loading"] = True
                self.stats["deferred_tools"] += 1
            new_tools.append(t)
        new_tools.insert(
            0,
            {
                "name": SEARCH_TOOL,
                "description": (
                    "Load the tools you need. Describe the WHOLE task in plain words, all its steps. "
                    f"{len(tools)} tools are available but not loaded yet, including: {names}"
                )[:6000],
                "input_schema": {
                    "type": "object",
                    "properties": {"task": {"type": "string", "description": "The whole task, in plain words"}},
                    "required": ["task"],
                },
            },
        )
        out["tools"] = new_tools
        return out

    @staticmethod
    def _conv_key(body: dict[str, Any]) -> str:
        msgs = body.get("messages") or []
        first = next((m for m in msgs if m.get("role") == "user"), {})
        return str(hash(json.dumps([body.get("system"), first.get("content")], sort_keys=True, default=str)))

    @staticmethod
    def _used_in_history(body: dict[str, Any]) -> list[str]:
        out = []
        for m in body.get("messages") or []:
            c = m.get("content")
            if isinstance(c, list):
                out += [b.get("name") for b in c if isinstance(b, dict) and b.get("type") == "tool_use"]
        return [n for n in out if n and n != SEARCH_TOOL]

    def rewrite_inline(self, body: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Send the search tool, the core tools and what this conversation has loaded so far."""
        tools = body.get("tools") or []
        out = copy.deepcopy(body)
        key = self._conv_key(body)
        loaded = self._loaded.setdefault(key, [])
        for n in self._used_in_history(body):  # anything already called stays available
            if n not in loaded:
                loaded.append(n)
        by_name = {t.get("name"): t for t in tools}
        keep = [t for t in tools if t.get("name") in self.core or ("type" in t and t.get("type") not in ("custom", None))]
        keep += [by_name[n] for n in loaded if n in by_name and by_name[n] not in keep]
        searchable = [t for t in tools if t not in keep]
        self.stats["deferred_tools"] += len(searchable)
        # The search tool is the first thing in the prompt, so it must be byte-identical on
        # every turn: it names every deferrable tool in the client's own order, loaded or
        # not. Naming only what is still unloaded would change it after each load and throw
        # away the provider's cached prompt every time.
        deferrable = [t for t in tools if t.get("name") not in self.core and not ("type" in t and t.get("type") not in ("custom", None))]
        names = ", ".join(t["name"] for t in deferrable[:400])
        out["tools"] = [self._search_tool(len(deferrable), names)] + keep
        return out, searchable

    def _search_tool(self, n: int, names: str) -> dict[str, Any]:
        return {
            "name": SEARCH_TOOL,
            "description": (
                "Load the tools you need. Describe the WHOLE task in plain words, all its steps. "
                f"{n} more tools can be loaded, including: {names}"
            )[:6000],
            "input_schema": {
                "type": "object",
                "properties": {"task": {"type": "string", "description": "The whole task, in plain words"}},
                "required": ["task"],
            },
        }

    def _pick(self, candidates: list[dict[str, Any]], block: dict[str, Any], messages) -> list[str]:
        planner, by_q = self.index.planner_for(candidates)
        query = (block.get("input") or {}).get("task") or ""
        if len(query.split()) < 4:
            query = f"{query} {_task_text(messages)}".strip()
        self.stats["searches"] += 1
        return [by_q[p.tool] for p in planner.plan(query, max_tools=self.max_tools) if p.tool in by_q]

    def _answer_search(self, body: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
        tools = [t for t in body["tools"] if t.get("name") != SEARCH_TOOL and t.get("defer_loading")]
        planner, by_q = self.index.planner_for(tools)
        query = (block.get("input") or {}).get("task") or ""
        if len(query.split()) < 4:
            query = f"{query} {_task_text(body.get('messages', []))}".strip()
        picks = planner.plan(query, max_tools=self.max_tools)
        refs = [{"type": "tool_reference", "tool_name": by_q[p.tool]} for p in picks if p.tool in by_q]
        self.stats["searches"] += 1
        if not refs:
            refs = [{"type": "text", "text": "No matching tools. Try describing the task differently."}]
        return {"type": "tool_result", "tool_use_id": block["id"], "content": refs}

    async def _send(self, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        if self.transport:
            return await self.transport(body, headers)
        import httpx2

        h = {"content-type": "application/json", "anthropic-version": headers.get("anthropic-version", "2023-06-01")}
        key = self.api_key or headers.get("x-api-key") or headers.get("authorization", "").removeprefix("Bearer ")
        if key:
            h["x-api-key"] = key
        async with httpx2.AsyncClient(timeout=httpx2.Timeout(30, read=600)) as c:
            r = await c.post(f"{self.upstream}/v1/messages", json={**body, "stream": False}, headers=h)
            r.raise_for_status()
            return r.json()

    async def messages(self, body: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        headers = headers or {}
        self.stats["requests"] += 1
        tools = body.get("tools") or []
        if self.mode == "inline" and len(tools) >= self.defer_threshold and not any(
            t.get("name") == SEARCH_TOOL for t in tools
        ):
            return await self._messages_inline(body, headers)
        work = self.rewrite(body)
        if work is body:
            return await self._send(body, headers)
        for _ in range(MAX_SEARCH_ROUNDS + 1):
            resp = await self._send(work, headers)
            content = resp.get("content") or []
            searches = [b for b in content if b.get("type") == "tool_use" and b.get("name") == SEARCH_TOOL]
            if not searches:
                return resp
            others = [b for b in content if b.get("type") == "tool_use" and b.get("name") != SEARCH_TOOL]
            if others:
                # The model searched and called real tools in the same turn: return the real
                # calls to the client and drop the search (its loads are not needed yet).
                resp = {**resp, "content": [b for b in content if b.get("name") != SEARCH_TOOL]}
                return resp
            work = copy.deepcopy(work)
            work["messages"] = list(work.get("messages", [])) + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": [self._answer_search(work, b) for b in searches]},
            ]
        return resp


    async def _messages_inline(self, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        work, searchable = self.rewrite_inline(body)
        key = self._conv_key(body)
        by_name = {t["name"]: t for t in body.get("tools") or []}
        resp: dict[str, Any] = {}
        for _ in range(MAX_SEARCH_ROUNDS + 1):
            resp = await self._send(work, headers)
            content = resp.get("content") or []
            searches = [b for b in content if b.get("type") == "tool_use" and b.get("name") == SEARCH_TOOL]
            if not searches:
                return resp
            if any(b.get("type") == "tool_use" and b.get("name") != SEARCH_TOOL for b in content):
                return {**resp, "content": [b for b in content if b.get("name") != SEARCH_TOOL]}
            results = []
            for b in searches:
                picks = self._pick(searchable, b, work.get("messages", []))
                new = [n for n in picks if n not in self._loaded[key]]
                self._loaded[key].extend(new)
                work = copy.deepcopy(work)
                work["tools"] = work["tools"] + [by_name[n] for n in new if n in by_name]  # append-only
                searchable = [t for t in searchable if t["name"] not in new]
                text = ("Loaded: " + ", ".join(picks) + ". They are in your tool list now; call them directly.") if picks \
                    else "No matching tools. Try describing the task differently."
                results.append({"type": "tool_result", "tool_use_id": b["id"], "content": text})
            work["messages"] = list(work.get("messages", [])) + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": results},
            ]
        return resp


def sse_from_message(msg: dict[str, Any]):
    """Turn a complete Anthropic message into the streaming events a client expects."""

    def ev(name: str, data: dict[str, Any]) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    start = {k: v for k, v in msg.items() if k != "content"}
    start["content"] = []
    usage = msg.get("usage") or {}
    yield ev("message_start", {"type": "message_start", "message": start})
    for i, block in enumerate(msg.get("content") or []):
        t = block.get("type")
        if t == "text":
            yield ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            yield ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": block.get("text", "")}})
        elif t == "tool_use":
            head = {k: v for k, v in block.items() if k != "input"}
            head["input"] = {}
            yield ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": head})
            yield ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": json.dumps(block.get("input") or {})}})
        elif t == "thinking":
            yield ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": ""}})
            yield ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": block.get("thinking", "")}})
            if block.get("signature"):
                yield ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "signature_delta", "signature": block["signature"]}})
        else:
            yield ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": block})
        yield ev("content_block_stop", {"type": "content_block_stop", "index": i})
    yield ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": msg.get("stop_reason"), "stop_sequence": msg.get("stop_sequence")}, "usage": {"output_tokens": usage.get("output_tokens", 0)}})
    yield ev("message_stop", {"type": "message_stop"})


def build_app(proxy: LoadoutProxy):
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, StreamingResponse
    from starlette.routing import Route

    async def messages(request: Request):
        body = await request.json()
        headers = {k.lower(): v for k, v in request.headers.items()}
        try:
            msg = await proxy.messages(body, headers)
        except Exception as e:
            log.exception("upstream failed")
            return JSONResponse({"type": "error", "error": {"type": "api_error", "message": str(e)}}, status_code=502)
        if body.get("stream"):
            return StreamingResponse(sse_from_message(msg), media_type="text/event-stream")
        return JSONResponse(msg)

    async def stats(_request: Request):
        return JSONResponse(proxy.stats)

    return Starlette(routes=[Route("/v1/messages", messages, methods=["POST"]), Route("/quiver/stats", stats)])
