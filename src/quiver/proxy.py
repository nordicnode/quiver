"""Model proxy: Quiver's tool search inside the model API itself.

Point any Anthropic-format client (Claude Code, many SDKs and agent apps) at ``/v1/messages``
or any OpenAI-format client at ``/v1/chat/completions`` instead of a model endpoint. The
proxy forwards to the upstream and, on the way through, keeps all but a few core tools out
of the prompt until the model asks for them with ``quiver_search_tools``, which the proxy
answers itself with the Quiver planner. The client never sees the search turns.

Three ways to load what the search found (``mode``):

* ``native``: tools are marked ``defer_loading`` and loaded with ``tool_reference`` blocks
  (Anthropic, DeepSeek's Anthropic format). The provider keeps the prompt cache valid.
* ``pinned``: the tools array never changes. Found tools arrive as text in the message stream
  and run through a dispatcher, ``quiver_call``, which the proxy turns back into the real tool
  call for the client (see ``quiver.pinned``). For every endpoint without deferred loading,
  in particular every ``/chat/completions`` endpoint.
* ``inline``: found tools are appended to the tools array. Kept as an explicit option; it
  costs a full prompt-cache rewrite on every load.

``auto`` picks native for Anthropic-format upstreams known to support ``defer_loading`` and
pinned everywhere else. Tools the proxy sends are serialised canonically (sorted keys, core
tools sorted by name), so equal catalogs give equal prefixes across sessions. In native mode
the proxy also places Anthropic cache breakpoints (``cache_breakpoints``).

Run: ``quiver proxy --port 8787`` then set ``ANTHROPIC_BASE_URL=http://127.0.0.1:8787`` (or
``OPENAI_BASE_URL=http://127.0.0.1:8787/v1``).
"""

from __future__ import annotations

import copy
import json
import logging
import os
from typing import Any

from quiver.catalog import SEP, Catalog, ToolRecord
from quiver.gateway import short_description, slim_schema
from quiver.pinned import (
    CALL_TOOL,
    INTERNAL,
    SEARCH_TOOL,
    AnthropicShape,
    Call,
    Ledger,
    OpenAIShape,
    Shape,
    ToolDef,
    Turn,
    canonical,
    chain,
    dumps,
    validate,
)
from quiver.planner import Planner
from quiver.resilience import ResilienceConfig, Upstream, UpstreamError, UpstreamRouter, UpstreamSpec
from quiver.retrieval.hybrid import HybridRetriever

log = logging.getLogger(__name__)

MAX_SEARCH_ROUNDS = 4
DEFAULT_UPSTREAM = "https://api.deepseek.com/anthropic"
DEFAULT_OPENAI_UPSTREAM = "https://api.deepseek.com"
MODES = ("auto", "native", "pinned", "inline")
MAX_BREAKPOINTS = 4  # Anthropic's limit per request
SEARCH_TASK_SCHEMA = {
    "type": "object",
    "properties": {"task": {"type": "string", "description": "The whole task, in plain words"}},
    "required": ["task"],
}
CALL_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Exact name of a tool that quiver_search_tools returned"},
        "arguments": {"type": "object", "description": "Arguments matching that tool's input_schema"},
    },
    "required": ["name", "arguments"],
}
CALL_DESCRIPTION = (
    "Run a tool that quiver_search_tools returned: give its exact name and arguments matching its "
    "input_schema. Tools already in your tool list are called directly."
)


def _record(tool: dict[str, Any]) -> ToolRecord:
    # "github__list_issues" is server "github", tool "list_issues": keeping the server lets the
    # planner use app affinity, and the qualified name round-trips to the client's name.
    name = tool["name"]
    server, _, short = name.partition(SEP)
    if not short:
        server, short = "client", name
    return ToolRecord(
        server=server,
        name=short,
        description=tool.get("description", "") or "",
        input_schema=tool.get("input_schema") or {"type": "object", "properties": {}},
    )


class ToolIndex:
    """A planner over one request's tool list, cached by the list's names and descriptions.

    ``enrich`` (optional) gets the records before indexing, e.g. to attach cached example
    requests (``Expander.apply``).
    """

    def __init__(self, retriever_factory=HybridRetriever, enrich=None) -> None:
        self._factory = retriever_factory
        self._enrich = enrich
        self._cache: dict[int, tuple[Catalog, Planner, dict[str, str]]] = {}

    def planner_for(self, tools: list[dict[str, Any]]) -> tuple[Planner, dict[str, str]]:
        key = hash(tuple((t.get("name"), t.get("description", "")) for t in tools))
        hit = self._cache.get(key)
        if hit:
            return hit[1], hit[2]
        cat = Catalog()
        by_q: dict[str, str] = {}
        records = []
        for t in tools:
            rec = _record(t)
            cat.add(rec)
            records.append(rec)
            by_q[rec.qualified] = t["name"]
        if self._enrich:
            self._enrich(records)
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


def _is_server_tool(t: dict[str, Any]) -> bool:
    return "type" in t and t.get("type") not in ("custom", None)


def usage_of(resp: dict[str, Any]) -> tuple[int, int, int]:
    """(input tokens in total, of which read from the prompt cache, output tokens), whatever
    the wire format: OpenAI/DeepSeek ``prompt_tokens`` or Anthropic ``input_tokens`` (which
    excludes cache reads and writes)."""
    u = resp.get("usage") or {}
    if "prompt_tokens" in u:
        total = int(u.get("prompt_tokens") or 0)
        cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens")
                     or u.get("prompt_cache_hit_tokens") or 0)
        return total, cached, int(u.get("completion_tokens") or 0)
    read = int(u.get("cache_read_input_tokens") or 0)
    total = int(u.get("input_tokens") or 0) + read + int(u.get("cache_creation_input_tokens") or 0)
    return total, read, int(u.get("output_tokens") or 0)


def _count_breakpoints(body: dict[str, Any]) -> int:
    n = 0

    def walk(node: Any) -> None:
        nonlocal n
        if isinstance(node, dict):
            if "cache_control" in node:
                n += 1
            for k, v in node.items():
                if k != "cache_control":
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(body.get("tools"))
    walk(body.get("system"))
    walk(body.get("messages"))
    return n


_MARKABLE = ("text", "image", "document", "tool_use", "tool_result", "search_result")


def place_breakpoints(out: dict[str, Any], client_count: int) -> int:
    """Add ``cache_control`` breakpoints to an Anthropic request: on the last tool that is
    part of the cached prefix, then on the last block of the latest message (the rolling
    breakpoint). Never more than four in total, counting the client's own, and never on a
    block the client already marked. Returns how many were added."""
    budget = MAX_BREAKPOINTS - client_count
    added = 0
    eph = {"type": "ephemeral"}
    # A deferred tool is not in the prefix and cannot carry cache_control.
    prefix_tools = [t for t in out.get("tools") or [] if not t.get("defer_loading")]
    if budget > 0 and prefix_tools and "cache_control" not in prefix_tools[-1]:
        prefix_tools[-1]["cache_control"] = dict(eph)
        budget -= 1
        added += 1
    msgs = out.get("messages") or []
    if budget > 0 and msgs:
        last = msgs[-1]
        c = last.get("content")
        if isinstance(c, str) and c:
            last["content"] = [{"type": "text", "text": c, "cache_control": dict(eph)}]
            added += 1
        elif isinstance(c, list):
            blocks = [b for b in c if isinstance(b, dict) and b.get("type") in _MARKABLE]
            if blocks and "cache_control" not in blocks[-1] and not (blocks[-1].get("type") == "text"
                                                                     and not blocks[-1].get("text")):
                blocks[-1]["cache_control"] = dict(eph)
                added += 1
    return added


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
        openai_upstream: str | None = None,
        cache_breakpoints: bool = True,
        enrich=None,
        ledger_size: int = 20_000,
        resilience: ResilienceConfig | None = None,
        http=None,
    ) -> None:
        self.upstream = (upstream or os.environ.get("QUIVER_UPSTREAM", DEFAULT_UPSTREAM)).rstrip("/")
        self.openai_upstream = (openai_upstream or os.environ.get("QUIVER_OPENAI_UPSTREAM", DEFAULT_OPENAI_UPSTREAM)
                                ).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("QUIVER_UPSTREAM_KEY", "")
        self.core = set(core or [])
        self.max_tools = max_tools
        self.defer_threshold = defer_threshold
        self.index = ToolIndex(retriever_factory, enrich)
        self.transport = transport  # for tests: an async callable(body, headers) -> dict
        self.cache_breakpoints = cache_breakpoints
        self.stats: dict[str, Any] = {
            "requests": 0, "searches": 0, "deferred_tools": 0, "healed_calls": 0, "breakpoints_added": 0,
            "upstream_requests": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
        }
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.mode_setting = mode
        self.mode = self.mode_for("anthropic")
        self._loaded: dict[str, list[str]] = {}  # inline: conversation key -> loaded tool names, in order
        self.ledger = Ledger(ledger_size)  # pinned: what the upstream saw, per assistant message
        self.resilience = resilience or ResilienceConfig()
        self._http = http  # for tests: a fake HTTP layer (see quiver.resilience.Http)
        self._routers: dict[str, UpstreamRouter] = {}
        for k in ("retries", "aborts", "breaker_trips", "fallbacks", "timeouts", "upstream_errors", "queued"):
            self.stats[k] = 0

    def router(self, shape: str) -> UpstreamRouter:
        """Primary upstream for a wire shape, then the configured fallbacks of that shape."""
        if shape not in self._routers:
            primary = UpstreamSpec(self.upstream if shape == "anthropic" else self.openai_upstream, shape,
                                   api_key=self.api_key or None)
            specs = [primary] + [f for f in self.resilience.fallbacks if f.shape == shape]
            self._routers[shape] = UpstreamRouter(
                [Upstream(sp, self.resilience, self._http, self.stats) for sp in specs], self.stats)
        return self._routers[shape]

    def cap_output(self, body: dict[str, Any]) -> dict[str, Any]:
        """Apply the default output cap when the client set none; a client's own cap stands."""
        caps = ("max_tokens", "max_completion_tokens", "max_output_tokens")
        if any(body.get(k) for k in caps) or not self.resilience.default_max_tokens:
            return body
        return {**body, "max_tokens": self.resilience.default_max_tokens}

    def mode_for(self, shape: str) -> str:
        """The loading mode for a client wire shape ("anthropic" or "openai")."""
        if shape == "openai":
            # Chat Completions has no deferred loading on any provider, and inline would
            # rewrite the prompt cache on every load: pinned is the only cache-safe choice.
            if self.mode_setting not in ("auto", "pinned"):
                log.info("mode %s is Anthropic-format only; /chat/completions uses pinned", self.mode_setting)
            return "pinned"
        if self.mode_setting != "auto":
            return self.mode_setting
        return "native" if ("deepseek" in self.upstream or "anthropic.com" in self.upstream) else "pinned"

    # ---------------------------------------------------------------- native

    def rewrite(self, body: dict[str, Any]) -> dict[str, Any]:
        """Defer all but the core tools and add the search tool. Small tool lists pass through.

        Tools are sent in a canonical order (search tool, then the tools that stay in the
        prompt sorted by name, then the deferred ones sorted by name) with sorted keys.
        """
        tools = body.get("tools") or []
        if len(tools) < self.defer_threshold or any(t.get("name") == SEARCH_TOOL for t in tools):
            return body
        client_breakpoints = _count_breakpoints(body)
        out = copy.deepcopy(body)
        kept, deferred = [], []
        for t in out["tools"]:
            # Server tools, core tools and tools the client marked for caching stay in the prompt.
            if _is_server_tool(t) or t["name"] in self.core or "cache_control" in t:
                kept.append(t)
            else:
                t["defer_loading"] = True
                deferred.append(t)
        self.stats["deferred_tools"] += len(deferred)
        names = ", ".join(sorted(t["name"] for t in deferred)[:400])
        search = self._search_tool(len(deferred), names)
        out["tools"] = canonical([search] + sorted(kept, key=lambda t: t.get("name", ""))
                                 + sorted(deferred, key=lambda t: t["name"]))
        if self.cache_breakpoints:
            self.stats["breakpoints_added"] += place_breakpoints(out, client_breakpoints)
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

    # ---------------------------------------------------------------- inline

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
        core = sorted((t for t in tools if t.get("name") in self.core or _is_server_tool(t)),
                      key=lambda t: t.get("name", ""))
        keep = core + [by_name[n] for n in loaded if n in by_name and by_name[n] not in core]
        searchable = [t for t in tools if t not in keep]
        self.stats["deferred_tools"] += len(searchable)
        # The search tool is the first thing in the prompt, so it must be byte-identical on
        # every turn: it names every deferrable tool, loaded or not. Naming only what is
        # still unloaded would change it after each load and throw away the cached prompt.
        deferrable = [t for t in tools if t.get("name") not in self.core and not _is_server_tool(t)]
        names = ", ".join(sorted(t["name"] for t in deferrable)[:400])
        out["tools"] = canonical([self._search_tool(len(deferrable), names)] + keep)
        return out, searchable

    def _search_tool(self, n: int, names: str, pinned: bool = False) -> dict[str, Any]:
        how = (" They come back with their input schemas; run them with quiver_call." if pinned else "")
        return {
            "name": SEARCH_TOOL,
            "description": (
                "Load the tools you need. Describe the WHOLE task in plain words, all its steps." + how
                + f" {n} more tools can be loaded, including: {names}"
            )[:6000],
            "input_schema": SEARCH_TASK_SCHEMA,
        }

    def _pick(self, candidates: list[dict[str, Any]], query: str, messages, max_tools: int | None = None) -> list[str]:
        if not candidates:
            return []
        planner, by_q = self.index.planner_for(candidates)
        if len(query.split()) < 4:
            query = f"{query} {_task_text(messages)}".strip()
        self.stats["searches"] += 1
        return [by_q[p.tool] for p in planner.plan(query, max_tools=max_tools or self.max_tools) if p.tool in by_q]

    def _answer_search(self, body: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
        tools = [t for t in body["tools"] if t.get("name") != SEARCH_TOOL and t.get("defer_loading")]
        names = self._pick(tools, (block.get("input") or {}).get("task") or "", body.get("messages", []))
        refs = [{"type": "tool_reference", "tool_name": n} for n in names]
        if not refs:
            refs = [{"type": "text", "text": "No matching tools. Try describing the task differently."}]
        return {"type": "tool_result", "tool_use_id": block["id"], "content": refs}

    # ---------------------------------------------------------------- transport

    def _account(self, resp: dict[str, Any]) -> None:
        total, cached, out = usage_of(resp)
        self.stats["upstream_requests"] += 1
        self.stats["input_tokens"] += total
        self.stats["cached_input_tokens"] += cached
        self.stats["output_tokens"] += out

    async def _send(self, body: dict[str, Any], headers: dict[str, str], shape: str = "anthropic") -> dict[str, Any]:
        body = self.cap_output({k: v for k, v in body.items() if k not in ("stream", "stream_options")})
        if self.transport:
            resp = await self.transport(json.loads(dumps(body)), headers)
        else:
            resp = await self.router(shape).complete(body, headers)
        self._account(resp)
        return resp

    # ---------------------------------------------------------------- entry points

    async def messages(self, body: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        """Anthropic ``/v1/messages``."""
        headers = headers or {}
        self.stats["requests"] += 1
        tools = body.get("tools") or []
        small = len(tools) < self.defer_threshold or any(t.get("name") in INTERNAL for t in tools)
        if small:
            return await self._send(body, headers)
        if self.mode == "pinned":
            return await self._pinned(AnthropicShape(), body, headers)
        if self.mode == "inline":
            return await self._messages_inline(body, headers)
        work = self.rewrite(body)
        resp: dict[str, Any] = {}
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
                return {**resp, "content": [b for b in content if b.get("name") != SEARCH_TOOL]}
            work = copy.deepcopy(work)
            work["messages"] = list(work.get("messages", [])) + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": [self._answer_search(work, b) for b in searches]},
            ]
        return resp

    async def chat_completions(self, body: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        """OpenAI ``/v1/chat/completions`` (always pinned: see ``mode_for``)."""
        headers = headers or {}
        self.stats["requests"] += 1
        shape = OpenAIShape()
        tools = shape.tools(body)
        if len(tools) < self.defer_threshold or any(t.name in INTERNAL for t in tools):
            return await self._send(body, headers, "openai")
        return await self._pinned(shape, body, headers)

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
                picks = self._pick(searchable, (b.get("input") or {}).get("task") or "", work.get("messages", []))
                new = [n for n in picks if n not in self._loaded[key]]
                self._loaded[key].extend(new)
                work = copy.deepcopy(work)
                work["tools"] = work["tools"] + canonical([by_name[n] for n in new if n in by_name])  # append-only
                searchable = [t for t in searchable if t["name"] not in new]
                text = ("Loaded: " + ", ".join(picks) + ". They are in your tool list now; call them directly.") if picks \
                    else "No matching tools. Try describing the task differently."
                results.append({"type": "tool_result", "tool_use_id": b["id"], "content": text})
            work["messages"] = list(work.get("messages", [])) + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": results},
            ]
        return resp

    # ---------------------------------------------------------------- pinned

    def pinned_tools(self, shape: Shape, defs: list[ToolDef]) -> tuple[list[dict[str, Any]], list[ToolDef]]:
        """The fixed tools array for a catalog, and the tools left to search."""
        core = sorted((d for d in defs if d.server_tool or d.name in self.core), key=lambda d: d.name)
        deferrable = sorted((d for d in defs if not (d.server_tool or d.name in self.core)), key=lambda d: d.name)
        names = ", ".join(d.name for d in deferrable[:400])
        search = self._search_tool(len(deferrable), names, pinned=True)
        tools = [shape.make_tool(search["name"], search["description"], search["input_schema"]),
                 shape.make_tool(CALL_TOOL, CALL_DESCRIPTION, CALL_SCHEMA)] + [d.raw for d in core]
        return canonical(tools), deferrable

    def _replay(self, shape: Shape, msgs: list[dict[str, Any]], seed: str, dispatchable: set[str]):
        """The client's history as the upstream saw it: hidden turns put back from the ledger,
        real calls of searched tools put back into ``quiver_call`` form."""
        out: list[dict[str, Any]] = []
        h = seed
        hits = 0
        for m in msgs:
            c = shape.canon(m)
            turn = self.ledger.get(Ledger.key(h, c)) if shape.is_assistant(m) else None
            if turn is not None:
                hits += 1
                out += copy.deepcopy(turn.before) + [copy.deepcopy(turn.assistant)]
            elif shape.is_assistant(m):
                out.append(shape.map_calls(copy.deepcopy(m), lambda call: shape.dispatch_call(
                    call, call.name, call.args if call.args is not None else {})
                    if call.name in dispatchable else call.raw))
            else:
                out.append(copy.deepcopy(m))
            h = chain(h, c)
        self.stats["ledger_hits"] = self.stats.get("ledger_hits", 0) + hits
        return out, h

    def _classify(self, c: Call, by_name: dict[str, ToolDef], pinned: set[str], cands, messages):
        """("pass", None) | ("real", (name, args)) | ("internal", (text, is_error))."""
        if c.name == SEARCH_TOOL:
            task = (c.args or {}).get("task") or ""
            found = [by_name[n] for n in self._pick(cands, str(task), messages)]
            if not found:
                return "internal", ("No matching tools. Try describing the task differently.", False)
            return "internal", (dumps({
                "tools": [{"name": d.name, "description": short_description(_record({"name": d.name, "description": d.description})),
                           "input_schema": slim_schema(d.input_schema)} for d in found],
                "how_to_call": "Run each with quiver_call(name, arguments); arguments must match its input_schema.",
            }), False)
        if c.name == CALL_TOOL:
            if not isinstance(c.args, dict) or not isinstance(c.args.get("name"), str):
                return "internal", ("quiver_call needs {\"name\": <tool name>, \"arguments\": {...}}.", True)
            name, inner = c.args["name"], c.args.get("arguments", {})
            if isinstance(inner, str):  # some models send the object as JSON text
                try:
                    inner = json.loads(inner) if inner.strip() else {}
                except ValueError:
                    inner = None
        elif c.name in pinned:
            return "pass", None
        else:  # the model called a searched tool by its own name: fine, if it exists
            name, inner = c.name, c.args
        d = by_name.get(name)
        if d is None or d.server_tool or name in INTERNAL:
            guess = name.replace(SEP, " ").replace("_", " ").replace("-", " ")
            alts = [by_name[n] for n in self._pick(cands, guess, [], max_tools=3)]
            text = f"There is no tool named {name!r}."
            if alts:
                text += " Closest: " + dumps([{"name": a.name, "input_schema": slim_schema(a.input_schema)} for a in alts])
            return "internal", (text, True)
        if name in pinned:
            return "real", (name, inner if isinstance(inner, dict) else {})
        problems = validate(d.input_schema, inner if inner is not None else "not JSON")
        if problems:
            self.stats["healed_calls"] += 1
            text = (f"The arguments for {name} do not fit its input schema: {'; '.join(problems)}. "
                    f"Expected arguments: {dumps(slim_schema(d.input_schema))}. Call quiver_call again with "
                    f"corrected arguments.")
            return "internal", (text, True)
        return "real", (name, inner)

    def _finish(self, shape: Shape, resp, a_up, verdicts, hidden, prefix: str) -> dict[str, Any]:
        """Hand the client its answer and remember what the upstream saw for it. Internal calls
        left in a turn that also has real ones are dropped, from the client's copy and from
        the upstream's record alike (an unanswered call would make the next request invalid)."""
        def upstream_form(c: Call) -> Any:
            return None if verdicts[c.id][0] == "internal" else c.raw

        def client_form(c: Call) -> Any:
            kind, val = verdicts[c.id]
            if kind == "internal":
                return None
            return c.raw if kind == "pass" else shape.real_call(c, *val)

        up_msg = shape.map_calls(a_up, upstream_form)
        client_msg = shape.map_calls(a_up, client_form)
        stop = None
        if verdicts and all(v[0] == "internal" for v in verdicts.values()):  # out of rounds: end in words
            note = "I could not find the right tools for this request."
            up_msg, client_msg = shape.ensure_text(up_msg, note), shape.ensure_text(client_msg, note)
            stop = "end_turn" if shape.name == "anthropic" else "stop"
        self.ledger.put(Ledger.key(prefix, shape.canon(client_msg)), Turn(hidden, up_msg))
        return shape.response(resp, client_msg, stop)

    async def _pinned(self, shape: Shape, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        defs = shape.tools(body)
        by_name = {d.name: d for d in defs}
        tools, deferrable = self.pinned_tools(shape, defs)
        self.stats["deferred_tools"] += len(deferrable)
        pinned = {SEARCH_TOOL, CALL_TOOL} | {d.name for d in defs if d.server_tool or d.name in self.core}
        dispatchable = {d.name for d in deferrable}
        cands = [{"name": d.name, "description": d.description, "input_schema": d.input_schema} for d in deferrable]
        # Everything that comes before the messages is part of the key: the same history over
        # a different catalog or system prompt is a different conversation.
        seed = chain(dumps(tools), chain(dumps([[d.name, d.description] for d in deferrable]), shape.seed(body)))
        upstream_msgs, prefix = self._replay(shape, body.get("messages") or [], seed, dispatchable)
        work = {k: v for k, v in body.items() if k not in ("tools", "messages", "stream", "stream_options")}
        work["tools"] = tools
        work["messages"] = upstream_msgs
        if "tool_choice" in body:
            work["tool_choice"] = shape.tool_choice(body["tool_choice"], pinned)
        hidden: list[dict[str, Any]] = []
        resp: dict[str, Any] = {}
        for rnd in range(MAX_SEARCH_ROUNDS + 1):
            resp = await self._send(work, headers, shape.name)
            a_up = shape.assistant(resp)
            # Call ids key the results and the ledger: fill in any the upstream left empty or repeated.
            seen_ids: set[str] = set()
            for i, c in enumerate(shape.calls(a_up)):
                if not c.id or c.id in seen_ids:
                    c.raw["id"] = f"call_q{chain(prefix, str(rnd))[:12]}_{i}"
                seen_ids.add(c.raw["id"])
            verdicts = {c.id: self._classify(c, by_name, pinned, cands, work["messages"]) for c in shape.calls(a_up)}
            internal = [cid for cid, v in verdicts.items() if v[0] == "internal"]
            final = len(internal) < len(verdicts) or not internal or rnd == MAX_SEARCH_ROUNDS
            if not final:
                results = [(cid, verdicts[cid][1][0], verdicts[cid][1][1]) for cid in internal]
                add = [a_up] + shape.results(results)
                hidden += add
                work = {**work, "messages": work["messages"] + add}
                continue
            return self._finish(shape, resp, a_up, verdicts, hidden, prefix)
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


def sse_from_chat_completion(resp: dict[str, Any], include_usage: bool = False):
    """Turn a complete chat completion into the streaming chunks an OpenAI client expects."""
    base = {k: resp.get(k) for k in ("id", "created", "model", "system_fingerprint") if k in resp}
    base["object"] = "chat.completion.chunk"
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}

    def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
        return "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"

    yield chunk({"role": "assistant", "content": ""})
    if msg.get("reasoning_content"):
        yield chunk({"reasoning_content": msg["reasoning_content"]})
    if msg.get("content"):
        yield chunk({"content": msg["content"]})
    for i, tc in enumerate(msg.get("tool_calls") or []):
        yield chunk({"tool_calls": [{"index": i, "id": tc.get("id"), "type": "function",
                                     "function": tc.get("function") or {}}]})
    yield chunk({}, choice.get("finish_reason") or "stop")
    if include_usage and resp.get("usage"):
        yield "data: " + json.dumps({**base, "choices": [], "usage": resp["usage"]}) + "\n\n"
    yield "data: [DONE]\n\n"


def _error_response(e: UpstreamError, shape: str):
    """An upstream failure in the client's own error format, with the provider's status when
    there was one, and Retry-After when the wait is known."""
    from starlette.responses import JSONResponse

    status = e.status or {"timeout": 504, "rate_limit": 429, "concurrency": 429, "circuit_open": 503}.get(e.kind, 502)
    headers = {"retry-after": str(max(1, round(e.retry_after)))} if e.retry_after is not None else None
    if e.kind == "client" and isinstance(e.body, dict):
        return JSONResponse(e.body, status_code=status, headers=headers)  # the request's own fault: as sent
    if shape == "anthropic":
        etype = {429: "rate_limit_error", 503: "overloaded_error", 529: "overloaded_error"}.get(status, "api_error")
        return JSONResponse({"type": "error", "error": {"type": etype, "message": str(e)}}, status_code=status,
                            headers=headers)
    return JSONResponse({"error": {"type": e.kind, "message": str(e)}}, status_code=status, headers=headers)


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
        except UpstreamError as e:
            return _error_response(e, "anthropic")
        except Exception as e:
            log.exception("upstream failed")
            return JSONResponse({"type": "error", "error": {"type": "api_error", "message": str(e)}}, status_code=502)
        if body.get("stream"):
            return StreamingResponse(sse_from_message(msg), media_type="text/event-stream")
        return JSONResponse(msg)

    async def chat(request: Request):
        body = await request.json()
        headers = {k.lower(): v for k, v in request.headers.items()}
        try:
            resp = await proxy.chat_completions(body, headers)
        except UpstreamError as e:
            return _error_response(e, "openai")
        except Exception as e:
            log.exception("upstream failed")
            return JSONResponse({"error": {"type": "api_error", "message": str(e)}}, status_code=502)
        if body.get("stream"):
            usage = bool((body.get("stream_options") or {}).get("include_usage"))
            return StreamingResponse(sse_from_chat_completion(resp, usage), media_type="text/event-stream")
        return JSONResponse(resp)

    async def stats(_request: Request):
        return JSONResponse(proxy.stats)

    return Starlette(routes=[
        Route("/v1/messages", messages, methods=["POST"]),
        Route("/v1/chat/completions", chat, methods=["POST"]),
        Route("/chat/completions", chat, methods=["POST"]),
        Route("/quiver/stats", stats),
    ])
