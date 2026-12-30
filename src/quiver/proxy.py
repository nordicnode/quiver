"""Model proxy: Quiver's tool search inside the model API itself.

Point any Anthropic-format client (Claude Code, many SDKs and agent apps) at ``/v1/messages``
or any OpenAI-format client at ``/v1/chat/completions`` instead of a model endpoint. The
proxy forwards to the upstream and, on the way through, keeps all but a few core tools out
of the prompt until the model asks for them with ``quiver_search_tools``, which the proxy
answers itself with the Quiver planner. The client never sees the search turns.

Three ways to load what the search found (``mode``):

* ``native``: tools are marked ``defer_loading`` and loaded with ``tool_reference`` blocks,
  for Anthropic-format upstreams that support deferred loading. The provider keeps the
  prompt cache valid.
* ``pinned``: the tools array never changes. Found tools arrive as text in the message stream
  and run through a dispatcher, ``quiver_call``, which the proxy turns back into the real tool
  call for the client (see ``quiver.pinned``). For every endpoint without deferred loading,
  in particular every ``/chat/completions`` endpoint.
* ``inline``: found tools are appended to the tools array. Kept as an explicit option; it
  costs a full prompt-cache rewrite on every load.

``auto`` finds out per upstream and model whether native works: until it is known, an
Anthropic-format request is tried natively and checked (see :class:`_NativeCheck`); if the
upstream rejects or ignores deferred loading, the same request is answered in pinned mode
instead and the result is remembered (:class:`CapabilityCache`). The client never sees the
failed try. Tools the proxy sends are serialised canonically (sorted keys, core tools sorted
by name), so equal catalogs give equal prefixes across sessions. In native mode the proxy
also places Anthropic cache breakpoints (``cache_breakpoints``).

There is no default upstream: give the Anthropic-format one (``upstream``), the
OpenAI-format one (``openai_upstream``), or both. A request in a format with no upstream gets
a 404 in that format.

Run: ``quiver proxy --openai-upstream https://api.your-provider.com/v1`` then set
``OPENAI_BASE_URL=http://127.0.0.1:8787/v1`` (or ``quiver proxy --upstream URL`` and
``ANTHROPIC_BASE_URL=http://127.0.0.1:8787``).
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import ipaddress
import json
import logging
import os
import threading
import time
from array import array
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from quiver.catalog import SEP, Catalog, ToolRecord
from quiver.faults import INTERNAL_MESSAGE, error_details, fault_details, provider_error_type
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
from quiver.streaming import AnthropicRelay, Emit, OpenAIRelay, Relay, message_events, sse_text
from quiver.tooltrim import trim_messages as trim_tool_messages

log = logging.getLogger(__name__)

MAX_SEARCH_ROUNDS = 4
UPSTREAM_ENV = {"anthropic": "QUIVER_UPSTREAM", "openai": "QUIVER_OPENAI_UPSTREAM"}
UPSTREAM_FLAG = {"anthropic": "--upstream", "openai": "--openai-upstream"}
FORMAT_NAME = {"anthropic": "Anthropic-format", "openai": "OpenAI-format"}
CAPABILITY_TTL_S = 7 * 24 * 3600  # re-check a remembered upstream capability after a week
MODES = ("auto", "native", "pinned", "inline")
# The field that caps the output, per wire format, in the order to try them on an upstream not
# known yet: Anthropic has one; Chat Completions has OpenAI's current field and the older one
# that compatible servers may know instead (see LoadoutProxy.cap_fields).
OUTPUT_CAP_FIELDS = {"anthropic": ("max_tokens",), "openai": ("max_completion_tokens", "max_tokens")}
OUTPUT_CAP_FIELDS_ANY = ("max_tokens", "max_completion_tokens", "max_output_tokens")
OUTPUT_CAP = "output_cap_field"  # CapabilityCache feature
MAX_BREAKPOINTS = 4  # Anthropic's limit per request
NO_TOOLS = "I could not find the right tools for this request."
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


def catalog_key(tools: list[dict[str, Any]]) -> str:
    """Content hash of a tool list: everything search reads from it (name, description and
    input schema), canonically serialised. Equal lists share one index; any change makes a new
    one."""
    doc = [[t.get("name"), t.get("description") or "", t.get("input_schema")] for t in tools]
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


class ToolIndex:
    """Search over one request's tool list, with an index cached per list (by
    :func:`catalog_key`, least recently used dropped beyond ``max_cached``).

    Building an index (embedding every tool, with dense search on) and planning are CPU work,
    so :meth:`asearch` runs them on a worker thread and the event loop keeps serving every
    other stream meanwhile. The worker is a single thread: the retrievers and the planner keep
    caches that are not safe to share between threads, and one worker also means two requests
    for the same new list build it once, not twice.

    ``enrich`` (optional) gets the records before indexing, e.g. to attach cached example
    requests (``Expander.apply``).
    """

    def __init__(self, retriever_factory=HybridRetriever, enrich=None, max_cached: int = 32) -> None:
        self._factory = retriever_factory
        self._enrich = enrich
        self.max_cached = max_cached
        self._cache: OrderedDict[str, tuple[Catalog, Planner, dict[str, str]]] = OrderedDict()
        self._lock = threading.Lock()  # guards the cache for direct (non-worker) callers
        self._worker: ThreadPoolExecutor | None = None
        self.builds = 0

    def planner_for(self, tools: list[dict[str, Any]]) -> tuple[Planner, dict[str, str]]:
        key = catalog_key(tools)
        with self._lock:
            hit = self._cache.get(key)
            if hit:
                self._cache.move_to_end(key)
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
            self.builds += 1
            self._cache[key] = (cat, planner, by_q)
            while len(self._cache) > self.max_cached:
                self._cache.popitem(last=False)
            return planner, by_q

    def search(self, tools: list[dict[str, Any]], query: str, max_tools: int) -> list[str]:
        """The client's names of the tools to load for ``query`` (blocking)."""
        planner, by_q = self.planner_for(tools)
        return [by_q[p.tool] for p in planner.plan(query, max_tools=max_tools) if p.tool in by_q]

    async def asearch(self, tools: list[dict[str, Any]], query: str, max_tools: int) -> list[str]:
        """:meth:`search` on the worker thread."""
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="quiver-search")
        return await asyncio.get_running_loop().run_in_executor(self._worker, self.search, tools, query, max_tools)


class CachingEmbedder:
    """An embedder with its vectors kept in memory by content hash, so a tool already embedded
    for one tool list is not embedded again for the next (an app adding one tool, or two apps
    sharing a server). Bounded: the least recently used vectors go first."""

    def __init__(self, inner: Any, max_vectors: int = 20_000) -> None:
        self.inner = inner
        self.name = getattr(inner, "name", "custom")
        self.max_vectors = max_vectors
        self._vecs: OrderedDict[str, array] = OrderedDict()
        self.embedded = 0  # texts actually sent to the model

    def _key(self, kind: str, text: str) -> str:
        return hashlib.sha256(f"{self.name}\0{kind}\0{text}".encode()).hexdigest()

    def _many(self, kind: str, texts: list[str], embed) -> list[list[float]]:
        keys = [self._key(kind, t) for t in texts]
        todo = list(dict.fromkeys(t for t, k in zip(texts, keys, strict=True) if k not in self._vecs))
        if todo:
            self.embedded += len(todo)
            for t, v in zip(todo, embed(todo), strict=True):
                self._vecs[self._key(kind, t)] = array("f", v)
        out = []
        for k in keys:
            self._vecs.move_to_end(k)
            out.append(list(self._vecs[k]))
        while len(self._vecs) > self.max_vectors:
            self._vecs.popitem(last=False)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._many("doc", texts, self.inner.embed_documents)

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        many = getattr(self.inner, "embed_queries", None)
        return self._many("query", texts, many or (lambda ts: [self.inner.embed_query(t) for t in ts]))

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]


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


@dataclass
class _InlineState:
    prefix: str  # content hash of the conversation up to the new assistant message
    loaded: list[str]  # tools in the tools array, in the order they were loaded
    by_name: dict[str, dict[str, Any]]
    searchable: list[dict[str, Any]]  # tools not loaded yet


@dataclass
class _PinnedRequest:
    by_name: dict[str, ToolDef]
    pinned: set[str]  # tool names in the fixed tools array
    cands: list[dict[str, Any]]  # the searchable tools
    prefix: str  # ledger key of the conversation up to the new assistant message
    work: dict[str, Any]  # the first upstream request
    hidden: list[dict[str, Any]] = field(default_factory=list)  # search turns the client never sees


def _fix_call_id(raw: dict[str, Any], seen: set[str], prefix: str, rnd: int, i: int) -> None:
    """Call ids key the results and the ledger: fill in one the upstream left empty or repeated
    (``i``: the call's position in its round), deterministically."""
    if not raw.get("id") or raw["id"] in seen:
        raw["id"] = f"call_q{chain(prefix, str(rnd))[:12]}_{i}"
    seen.add(raw["id"])


def default_capability_cache() -> Path:
    """Where ``quiver proxy`` remembers which upstreams support deferred loading."""
    base = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(base).expanduser() / "quiver" / "upstreams.json"


class CapabilityCache:
    """Whether an upstream (and model) honours deferred loading, as found by trying it.

    Kept in memory and, when ``path`` is given, in a small JSON file so the next run does not
    have to find out again. Entries older than ``ttl_s`` are tried again: providers add
    features. A file that cannot be read or written is ignored (logged), never fatal.
    """

    def __init__(self, path: str | Path | None = None, ttl_s: float = CAPABILITY_TTL_S, clock=time.time) -> None:
        self.path = Path(path).expanduser() if path else None
        self.ttl_s = ttl_s
        self.clock = clock
        self._entries: dict[str, dict[str, Any]] = {}
        if self.path and self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                self._entries = {k: v for k, v in data.items()
                                 if isinstance(v, dict) and (isinstance(v.get("native"), bool) or "value" in v)}
            except (OSError, ValueError, AttributeError) as e:
                log.warning("ignoring unreadable capability cache %s: %s", self.path, e)

    @staticmethod
    def key(upstream: str, model: Any) -> str:
        return f"{upstream} {model or ''}".strip()

    def get(self, upstream: str, model: Any) -> bool | None:
        """True: native works; False: it does not; None: not known (yet, or any more)."""
        e = self._fresh(self.key(upstream, model))
        return None if e is None else e["native"]

    def _fresh(self, key: str) -> dict[str, Any] | None:
        e = self._entries.get(key)
        if e is None or self.clock() - float(e.get("checked", 0)) > self.ttl_s:
            return None
        return e

    @staticmethod
    def feature_key(feature: str, upstream: str, model: Any) -> str:
        return f"{feature}@{CapabilityCache.key(upstream, model)}"

    def get_feature(self, feature: str, upstream: str, model: Any) -> tuple[bool, Any]:
        """(known, value) of another learned property of an upstream and model, such as which
        field caps its output."""
        e = self._fresh(self.feature_key(feature, upstream, model))
        return (False, None) if e is None else (True, e["value"])

    def put_feature(self, feature: str, upstream: str, model: Any, value: Any, why: str) -> None:
        k = self.feature_key(feature, upstream, model)
        log.info("upstream %s: %s = %r (%s)", k, feature, value, why)
        self._entries[k] = {"value": value, "checked": self.clock(), "why": why}
        if self.path:
            self._save()

    def put(self, upstream: str, model: Any, native: bool, why: str) -> None:
        k = self.key(upstream, model)
        log.info("upstream %s: deferred loading %s (%s)", k, "works" if native else "unsupported", why)
        self._entries[k] = {"native": native, "checked": self.clock(), "why": why}
        if self.path:
            self._save()

    def _save(self) -> None:
        """Merge into the file under its lock (``quiver.statefile``): entries only the file has
        are kept, and for a key both have the newer check wins."""
        assert self.path is not None
        from quiver.statefile import merge_keys, update_json

        mine = dict(self._entries)

        def newer(disk: Any, ours: Any) -> Any:
            ok = isinstance(disk, dict) and float(disk.get("checked", 0)) > float(ours.get("checked", 0))
            return disk if ok else ours

        try:
            self._entries = update_json(self.path, lambda disk: merge_keys(disk, mine, prefer=newer), {}, indent=1)
        except (OSError, ValueError) as e:
            log.warning("could not write capability cache %s: %s", self.path, e)


class NativeUnsupported(Exception):
    """The upstream did not honour deferred loading for this request."""


class _NativeCheck:
    """Watches one native-mode request for proof either way that the upstream honours
    ``defer_loading`` and ``tool_reference``.

    * Unsupported: the model calls a deferred tool that no search loaded. Its schema reached
      the model, so the upstream ignored ``defer_loading`` (raised from :meth:`calls`). An
      upstream that rejects the fields answers with a 4xx instead, which the proxy tells
      apart from a fault in the request itself by answering the same request in pinned mode.
    * Supported: a request carrying ``tool_reference`` blocks came back, and nothing it
      called was a tool that was never loaded (``confirmed``).
    """

    def __init__(self) -> None:
        self.deferred: set[str] = set()
        self.loaded: set[str] = set()
        self.referenced = False  # the request in flight carries tool_reference blocks
        self.confirmed = False

    def calls(self, names: list[str]) -> None:
        """The tools one upstream answer called."""
        unseen = sorted(n for n in names if n in self.deferred and n not in self.loaded)
        if unseen:
            raise NativeUnsupported(f"called deferred tool {unseen[0]!r} that no search loaded")
        if self.referenced:
            self.confirmed = True

    def next_request(self, work: dict[str, Any]) -> None:
        """The proxy is about to send ``work``: note what is deferred and what its search
        answers load."""
        self.deferred = {t.get("name") for t in work.get("tools") or [] if t.get("defer_loading")}
        refs = {c.get("tool_name") for m in work.get("messages") or [] if isinstance(m.get("content"), list)
                for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"
                for c in (b.get("content") if isinstance(b.get("content"), list) else [])
                if isinstance(c, dict) and c.get("type") == "tool_reference"}
        refs.discard(None)
        # A tool the conversation already called is in the model's context through the history.
        used = {b.get("name") for m in work.get("messages") or [] if isinstance(m.get("content"), list)
                for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_use"}
        self.loaded |= refs | used
        self.referenced = bool(refs)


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
        capabilities: CapabilityCache | None = None,
        trim_tool_results: bool = False,
        tool_result_budget_chars: int = 8000,
    ) -> None:
        # No default provider: an upstream is given here or in the environment, or that wire
        # format is not served.
        self.upstream = (upstream or os.environ.get(UPSTREAM_ENV["anthropic"]) or "").rstrip("/")
        self.openai_upstream = (openai_upstream or os.environ.get(UPSTREAM_ENV["openai"]) or "").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("QUIVER_UPSTREAM_KEY", "")
        self.core = set(core or [])
        self.max_tools = max_tools
        self.defer_threshold = defer_threshold
        self.index = ToolIndex(retriever_factory, enrich)
        self.transport = transport  # for tests: an async callable(body, headers) -> dict
        self.cache_breakpoints = cache_breakpoints
        self.trim_tool_results = trim_tool_results
        self.tool_result_budget_chars = tool_result_budget_chars
        self.stats: dict[str, Any] = {
            "requests": 0, "searches": 0, "deferred_tools": 0, "healed_calls": 0, "breakpoints_added": 0,
            "upstream_requests": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
            "native_probes": 0, "native_fallbacks": 0, "tool_results_trimmed": 0, "tool_result_chars_saved": 0,
        }
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.mode_setting = mode
        self.capabilities = capabilities or CapabilityCache()
        # inline: what was loaded by the end of each assistant message the client was given, by
        # the content hash of the conversation through it (LRU, like the pinned ledger).
        self._loaded: OrderedDict[str, tuple[str, ...]] = OrderedDict()
        self.inline_size = ledger_size
        self.ledger = Ledger(ledger_size)  # pinned: what the upstream saw, per assistant message
        self.resilience = resilience or ResilienceConfig()
        self._http = http  # for tests: a fake HTTP layer (see quiver.resilience.Http)
        self._routers: dict[str, UpstreamRouter] = {}
        for k in ("retries", "aborts", "breaker_trips", "fallbacks", "timeouts", "upstream_errors", "queued"):
            self.stats[k] = 0

    def _trim_message_list(self, shape: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.trim_tool_results or self.tool_result_budget_chars <= 0:
            return messages
        return trim_tool_messages(messages, shape, self.tool_result_budget_chars, self.stats)

    def _trimmed_body(self, body: dict[str, Any], shape: str) -> dict[str, Any]:
        """A copy of ``body`` with oversized tool results trimmed for the outgoing request.
        The client's request is never modified."""
        messages = body.get("messages")
        if not isinstance(messages, list):
            return body
        trimmed = self._trim_message_list(shape, messages)
        if trimmed is messages:
            return body
        return {**body, "messages": trimmed}

    def upstream_for(self, shape: str) -> str:
        """The primary upstream URL for a wire shape ("anthropic" or "openai"); "" if none."""
        return self.upstream if shape == "anthropic" else self.openai_upstream

    def serves(self, shape: str) -> bool:
        return bool(self.transport or self.upstream_for(shape))

    def _require(self, shape: str) -> None:
        """Refuse a request in a wire format this proxy has no upstream for, in that format."""
        if self.serves(shape):
            return
        msg = (f"This Quiver proxy has no {FORMAT_NAME[shape]} upstream. Start it with "
               f"{UPSTREAM_FLAG[shape]} URL (or set {UPSTREAM_ENV[shape]}).")
        body = ({"type": "error", "error": {"type": "not_found_error", "message": msg}} if shape == "anthropic"
                else {"error": {"type": "invalid_request_error", "code": "no_upstream", "message": msg}})
        raise UpstreamError("client", msg, 404, body, upstream="quiver", fault="no_upstream")

    def router(self, shape: str) -> UpstreamRouter:
        """Primary upstream for a wire shape, then the configured fallbacks of that shape."""
        if shape not in self._routers:
            primary = UpstreamSpec(self.upstream_for(shape), shape, api_key=self.api_key or None)
            specs = [primary] + [f for f in self.resilience.fallbacks if f.shape == shape]
            self._routers[shape] = UpstreamRouter(
                [Upstream(sp, self.resilience, self._http, self.stats) for sp in specs], self.stats)
        return self._routers[shape]

    def cap_fields(self, body: dict[str, Any], shape: str) -> list[str | None]:
        """The output-cap fields to try, in order, for a request the client set no cap on (None:
        send no cap). ``[None]`` when nothing is to be added: the client set its own cap, or the
        default cap is off.

        The field depends on the API, and for Chat Completions on the upstream: OpenAI's own
        field is ``max_completion_tokens`` (its reasoning models reject ``max_tokens``), while
        some compatible servers know only ``max_tokens``. So for an upstream and model not
        known yet the proxy tries ``max_completion_tokens``, then ``max_tokens``, then no cap,
        and remembers the first one the upstream accepts (:meth:`_capped`)."""
        if any(body.get(k) for k in OUTPUT_CAP_FIELDS_ANY) or not self.resilience.default_max_tokens:
            return [None]
        known, field_ = self.capabilities.get_feature(OUTPUT_CAP, self.upstream_for(shape), body.get("model"))
        if known:
            return [field_]
        fields: list[str | None] = list(OUTPUT_CAP_FIELDS[shape])
        return fields + [None] if len(fields) > 1 else fields

    def cap_output(self, body: dict[str, Any], shape: str = "anthropic") -> dict[str, Any]:
        """``body`` with the default output cap in the first field :meth:`cap_fields` tries."""
        field_ = self.cap_fields(body, shape)[0]
        return body if field_ is None else {**body, field_: self.resilience.default_max_tokens}

    async def _capped(self, body: dict[str, Any], shape: str,
                      send: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
        """Send ``body`` with the default output cap in the field this upstream accepts. While
        that is not known, a request the upstream refuses as invalid (400/422, before any of
        the answer went out) is sent again with the next field, then with none; the field of
        the first accepted try is remembered. When it is refused even with no cap, the fault is
        the request's own and that refusal is raised."""
        fields = self.cap_fields(body, shape)
        probing = len(fields) > 1
        attempts = 0
        for i, field_ in enumerate(fields):
            try:
                resp = await send(body if field_ is None else {**body, field_: self.resilience.default_max_tokens})
            except UpstreamError as e:
                attempts += e.attempts
                e.attempts = attempts
                refused = (e.kind == "client" and e.status in (400, 422) and not e.delivered
                           and e.upstream in ("", self.upstream_for(shape)))
                if not (probing and refused) or i + 1 == len(fields):
                    raise
                log.info("upstream %s refused the request with output cap %s (HTTP %s); trying %s",
                         self.upstream_for(shape), field_, e.status, fields[i + 1] or "no cap")
                continue
            if probing:
                if field_ is None:
                    log.warning("upstream %s accepts no output-cap field; requests go uncapped",
                                self.upstream_for(shape))
                self.capabilities.put_feature(OUTPUT_CAP, self.upstream_for(shape), body.get("model"), field_,
                                              f"accepted {field_ or 'a request with no cap'}")
            return resp
        raise AssertionError("unreachable")

    @property
    def mode(self) -> str:
        """The loading mode for ``/v1/messages`` as far as it is known (see :meth:`mode_for`)."""
        return self.mode_for("anthropic")

    def mode_for(self, shape: str, model: Any = None) -> str:
        """The loading mode for a client wire shape ("anthropic" or "openai") and model:
        native, pinned or inline, or "auto" while it is not known whether the upstream
        supports deferred loading (the next request finds out)."""
        if shape == "openai":
            # Chat Completions has no deferred loading on any provider, and inline would
            # rewrite the prompt cache on every load: pinned is the only cache-safe choice.
            if self.mode_setting not in ("auto", "pinned"):
                log.info("mode %s is Anthropic-format only; /chat/completions uses pinned", self.mode_setting)
            return "pinned"
        if self.mode_setting != "auto":
            return self.mode_setting
        known = self.capabilities.get(self.upstream, model)
        return "auto" if known is None else "native" if known else "pinned"

    def _learned(self, model: Any, native: bool, why: str) -> None:
        self.capabilities.put(self.upstream, model, native, why)

    # ---------------------------------------------------------------- native

    def rewrite(self, body: dict[str, Any]) -> dict[str, Any]:
        """Defer all but the core tools and add the search tool. Small tool lists pass through.

        Tools are sent in a canonical order (search tool, then the tools that stay in the
        prompt sorted by name, then the deferred ones sorted by name) with sorted keys.
        """
        tools = body.get("tools") or []
        if len(tools) < self.defer_threshold or any(t.get("name") == SEARCH_TOOL for t in tools):
            return self._trimmed_body(body, "anthropic")
        client_breakpoints = _count_breakpoints(body)
        out = copy.deepcopy(body)
        if isinstance(out.get("messages"), list):
            out["messages"] = self._trim_message_list("anthropic", out["messages"])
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

    def _inline_history(self, body: dict[str, Any]) -> tuple[str, list[str]]:
        """(content hash of the conversation so far, the tools loaded by its latest assistant
        message the proxy remembers). Keyed on the whole history, not on how it opens: two
        conversations that start alike are still two conversations."""
        shape = AnthropicShape()
        h = chain(dumps(sorted(str(t.get("name", "")) for t in body.get("tools") or [])), shape.seed(body))
        loaded: list[str] = []
        for m in body.get("messages") or []:
            h = chain(h, shape.canon(m))
            if shape.is_assistant(m) and h in self._loaded:
                self._loaded.move_to_end(h)
                loaded = list(self._loaded[h])
        return h, loaded

    def _remember_inline(self, state: _InlineState, client_msg: dict[str, Any]) -> None:
        """Remember what ``state`` loaded, for the conversation once it holds ``client_msg``."""
        if not state.loaded:
            return
        key = chain(state.prefix, AnthropicShape().canon(client_msg))
        self._loaded[key] = tuple(state.loaded)
        self._loaded.move_to_end(key)
        while len(self._loaded) > self.inline_size:
            self._loaded.popitem(last=False)

    @staticmethod
    def _used_in_history(body: dict[str, Any]) -> list[str]:
        out = []
        for m in body.get("messages") or []:
            c = m.get("content")
            if isinstance(c, list):
                out += [b.get("name") for b in c if isinstance(b, dict) and b.get("type") == "tool_use"]
        return [n for n in out if n and n != SEARCH_TOOL]

    # ---------------------------------------------------------------- inline

    def rewrite_inline(self, body: dict[str, Any]) -> tuple[dict[str, Any], _InlineState]:
        """Send the search tool, the core tools and what this conversation has loaded so far."""
        tools = body.get("tools") or []
        out = copy.deepcopy(body)
        if isinstance(out.get("messages"), list):
            out["messages"] = self._trim_message_list("anthropic", out["messages"])
        prefix, loaded = self._inline_history(body)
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
        return out, _InlineState(prefix, loaded, {t["name"]: t for t in tools}, searchable)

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

    async def _pick(self, candidates: list[dict[str, Any]], query: str, messages,
                    max_tools: int | None = None) -> list[str]:
        if not candidates:
            return []
        if len(query.split()) < 4:
            query = f"{query} {_task_text(messages)}".strip()
        self.stats["searches"] += 1
        return await self.index.asearch(candidates, query, max_tools or self.max_tools)

    async def _answer_search(self, body: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
        tools = [t for t in body["tools"] if t.get("name") != SEARCH_TOOL and t.get("defer_loading")]
        names = await self._pick(tools, (block.get("input") or {}).get("task") or "", body.get("messages", []))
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
        async def send(b: dict[str, Any]) -> dict[str, Any]:
            if self.transport:
                return await self.transport(json.loads(dumps(b)), headers)
            return await self.router(shape).complete(b, headers)

        resp = await self._capped({k: v for k, v in body.items() if k not in ("stream", "stream_options")}, shape, send)
        self._account(resp)
        return resp

    # ---------------------------------------------------------------- entry points

    async def messages(self, body: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        """Anthropic ``/v1/messages``."""
        headers = headers or {}
        self._require("anthropic")
        self.stats["requests"] += 1
        tools = body.get("tools") or []
        small = len(tools) < self.defer_threshold or any(t.get("name") in INTERNAL for t in tools)
        if small:
            return await self._send(self._trimmed_body(body, "anthropic"), headers)
        mode = self.mode_for("anthropic", body.get("model"))
        if mode == "pinned":
            return await self._pinned(AnthropicShape(), body, headers)
        if mode == "inline":
            return await self._messages_inline(body, headers)
        if mode == "auto":
            return await self._probe(body, headers)
        return await self._native(body, headers)

    async def _probe(self, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        """Auto mode on an upstream not known yet: answer natively while checking that the
        upstream honours deferred loading; if it does not, answer the same request in pinned
        mode. Either way the outcome is remembered, and the client sees one normal answer."""
        model = body.get("model")
        self.stats["native_probes"] += 1
        check = _NativeCheck()
        try:
            resp = await self._native(body, headers, check)
        except NativeUnsupported as e:
            self._learned(model, False, str(e))
            return await self._pinned_instead(body, headers)
        except UpstreamError as e:
            if not self._maybe_unsupported(e):
                raise
            # Rejected. Deferred loading is the likely cause, but the request itself may be at
            # fault (a bad key or model): only a pinned answer to the same request tells.
            resp = await self._pinned_instead(body, headers)
            self._learned(model, False, f"rejected the request with HTTP {e.status}: {e.message[:200]}")
            return resp
        if check.confirmed:
            self._learned(model, True, "a tool_reference round trip worked")
        return resp

    def _maybe_unsupported(self, e: UpstreamError) -> bool:
        """A native-mode failure that may mean the primary upstream cannot do deferred loading:
        it refused the request as invalid (not a rate limit, outage or timeout) before any of
        the answer reached the client."""
        return e.kind == "client" and not e.delivered and e.upstream in ("", self.upstream)

    async def _pinned_instead(self, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        self.stats["native_fallbacks"] += 1
        return await self._pinned(AnthropicShape(), body, headers)

    async def _native(self, body: dict[str, Any], headers: dict[str, str],
                      check: _NativeCheck | None = None) -> dict[str, Any]:
        async def nxt(work, content, searches):
            return await self._native_next(work, content, searches)

        return await self._search_loop(self.rewrite(body), headers, nxt, check)

    async def _search_loop(self, work: dict[str, Any], headers: dict[str, str], nxt,
                           check: _NativeCheck | None = None) -> dict[str, Any]:
        """The non-streamed search loop of native and inline mode: send, answer the model's
        searches inside the proxy (``nxt`` builds the next request), until it answers. Words
        the model wrote in a search round open the client's message, as when streamed."""
        resp: dict[str, Any] = {}
        earlier: list[dict[str, Any]] = []
        for rnd in range(MAX_SEARCH_ROUNDS + 1):
            if check:
                check.next_request(work)
            resp = await self._send(work, headers)
            content = resp.get("content") or []
            if check:
                check.calls([b.get("name") for b in content if b.get("type") == "tool_use"])
            searches = [b for b in content if b.get("type") == "tool_use" and b.get("name") == SEARCH_TOOL]
            if not searches:
                return self._with_earlier(resp, earlier)
            others = [b for b in content if b.get("type") == "tool_use" and b.get("name") != SEARCH_TOOL]
            if others:
                # The model searched and called real tools in the same turn: return the real
                # calls to the client and drop the search (its loads are not needed yet).
                return self._with_earlier({**resp, "content": [b for b in content if b.get("name") != SEARCH_TOOL]},
                                          earlier)
            if rnd == MAX_SEARCH_ROUNDS:
                # Out of rounds and still searching: the client has no search tool, so end in
                # words instead of handing it a call it cannot run.
                shape = AnthropicShape()
                msg = shape.ensure_text(self._with_earlier(
                    {**resp, "content": [b for b in content if b.get("name") != SEARCH_TOOL]}, earlier), NO_TOOLS)
                return {**msg, "stop_reason": "end_turn"}
            earlier.append({"role": "assistant", "content": content})
            work = await nxt(work, content, searches)
        raise AssertionError("unreachable")

    @staticmethod
    def _with_earlier(resp: dict[str, Any], earlier: list[dict[str, Any]]) -> dict[str, Any]:
        if not earlier:
            return resp
        return {**resp, "content": AnthropicShape().with_earlier_text(
            {"role": "assistant", "content": resp.get("content") or []}, earlier)["content"]}

    async def _native_next(self, work: dict[str, Any], content: list[dict[str, Any]],
                     searches: list[dict[str, Any]]) -> dict[str, Any]:
        """The next request of a native search loop: the search turn and its answer appended."""
        work = copy.deepcopy(work)
        work["messages"] = list(work.get("messages", [])) + [
            {"role": "assistant", "content": content},
            {"role": "user", "content": [await self._answer_search(work, b) for b in searches]},
        ]
        return work

    async def chat_completions(self, body: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        """OpenAI ``/v1/chat/completions`` (always pinned: see ``mode_for``)."""
        headers = headers or {}
        self._require("openai")
        self.stats["requests"] += 1
        shape = OpenAIShape()
        tools = shape.tools(body)
        if len(tools) < self.defer_threshold or any(t.name in INTERNAL for t in tools):
            return await self._send(self._trimmed_body(body, "openai"), headers, "openai")
        return await self._pinned(shape, body, headers)

    async def _messages_inline(self, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        work, state = self.rewrite_inline(body)

        async def nxt(work, content, searches):
            return await self._inline_next(work, content, searches, state)

        resp = await self._search_loop(work, headers, nxt)
        self._remember_inline(state, {"role": "assistant", "content": resp.get("content") or []})
        return resp

    async def _inline_next(self, work: dict[str, Any], content: list[dict[str, Any]], searches: list[dict[str, Any]],
                     state: _InlineState) -> dict[str, Any]:
        """The next request of an inline search loop: found tools appended to the tool list,
        the search turn and its answer to the messages."""
        loaded = state.loaded
        results = []
        for b in searches:
            picks = await self._pick(state.searchable, (b.get("input") or {}).get("task") or "", work.get("messages", []))
            new = [n for n in picks if n not in loaded]
            loaded.extend(new)
            work = copy.deepcopy(work)
            work["tools"] = work["tools"] + canonical([state.by_name[n] for n in new if n in state.by_name])  # append-only
            state.searchable = [t for t in state.searchable if t["name"] not in new]
            text = ("Loaded: " + ", ".join(picks) + ". They are in your tool list now; call them directly.") if picks \
                else "No matching tools. Try describing the task differently."
            results.append({"type": "tool_result", "tool_use_id": b["id"], "content": text})
        work["messages"] = list(work.get("messages", [])) + [
            {"role": "assistant", "content": content},
            {"role": "user", "content": results},
        ]
        return work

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

    def _replay(self, shape: Shape, msgs: list[dict[str, Any]], seed: str, dispatchable: set[str],
                trimmed: list[dict[str, Any]] | None = None):
        """The client's history as the upstream saw it: hidden turns put back from the ledger,
        real calls of searched tools put back into ``quiver_call`` form. Ledger identity is
        computed from the client's original messages; ``trimmed`` only changes what is sent."""
        out: list[dict[str, Any]] = []
        h = seed
        hits = 0
        for idx, m in enumerate(msgs):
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
                source = trimmed[idx] if trimmed is not None and idx < len(trimmed) else m
                out.append(copy.deepcopy(source))
            h = chain(h, c)
        self.stats["ledger_hits"] = self.stats.get("ledger_hits", 0) + hits
        return out, h

    async def _classify(self, c: Call, by_name: dict[str, ToolDef], pinned: set[str], cands, messages):
        """("pass", None) | ("real", (name, args)) | ("internal", (text, is_error))."""
        if c.name == SEARCH_TOOL:
            task = (c.args or {}).get("task") or ""
            found = [by_name[n] for n in await self._pick(cands, str(task), messages)]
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
            alts = [by_name[n] for n in await self._pick(cands, guess, [], max_tools=3)]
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

    def _finish(self, shape: Shape, resp, a_up, verdicts, hidden, prefix: str,
                earlier: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Hand the client its answer and remember what the upstream saw for it. Internal calls
        left in a turn that also has real ones are dropped, from the client's copy and from
        the upstream's record alike (an unanswered call would make the next request invalid).
        Words the model wrote in ``earlier`` (hidden) rounds open the client's message, as they
        do when the answer is streamed; the upstream has them in the hidden turns."""
        def upstream_form(c: Call) -> Any:
            return None if verdicts[c.id][0] == "internal" else c.raw

        def client_form(c: Call) -> Any:
            kind, val = verdicts[c.id]
            if kind == "internal":
                return None
            return c.raw if kind == "pass" else shape.real_call(c, *val)

        up_msg = shape.map_calls(a_up, upstream_form)
        client_msg = shape.with_earlier_text(shape.map_calls(a_up, client_form), earlier or [])
        stop = None
        if verdicts and all(v[0] == "internal" for v in verdicts.values()):  # out of rounds: end in words
            up_msg, client_msg = shape.ensure_text(up_msg, NO_TOOLS), shape.ensure_text(client_msg, NO_TOOLS)
            stop = "end_turn" if shape.name == "anthropic" else "stop"
        self.ledger.put(Ledger.key(prefix, shape.canon(client_msg)), Turn(hidden, up_msg))
        return shape.response(resp, client_msg, stop)

    def _pinned_setup(self, shape: Shape, body: dict[str, Any]) -> _PinnedRequest:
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
        msgs = body.get("messages") or []
        trimmed = self._trim_message_list(shape.name, msgs)
        upstream_msgs, prefix = self._replay(shape, msgs, seed, dispatchable, trimmed)
        work = {k: v for k, v in body.items() if k not in ("tools", "messages", "stream", "stream_options")}
        work["tools"] = tools
        work["messages"] = upstream_msgs
        if "tool_choice" in body:
            work["tool_choice"] = shape.tool_choice(body["tool_choice"], pinned)
        return _PinnedRequest(by_name, pinned, cands, prefix, work)

    async def _pinned(self, shape: Shape, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        req = self._pinned_setup(shape, body)
        work = req.work
        resp: dict[str, Any] = {}
        earlier: list[dict[str, Any]] = []  # the assistant messages of hidden rounds
        for rnd in range(MAX_SEARCH_ROUNDS + 1):
            resp = await self._send(work, headers, shape.name)
            a_up = shape.assistant(resp)
            seen_ids: set[str] = set()
            for i, c in enumerate(shape.calls(a_up)):
                _fix_call_id(c.raw, seen_ids, req.prefix, rnd, i)
            verdicts = {c.id: await self._classify(c, req.by_name, req.pinned, req.cands, work["messages"])
                        for c in shape.calls(a_up)}
            internal = [cid for cid, v in verdicts.items() if v[0] == "internal"]
            final = len(internal) < len(verdicts) or not internal or rnd == MAX_SEARCH_ROUNDS
            if not final:
                results = [(cid, verdicts[cid][1][0], verdicts[cid][1][1]) for cid in internal]
                add = [a_up] + shape.results(results)
                req.hidden += add
                earlier.append(a_up)
                work = {**work, "messages": work["messages"] + add}
                continue
            return self._finish(shape, resp, a_up, verdicts, req.hidden, req.prefix, earlier)
        return resp

    # ---------------------------------------------------------------- live streaming

    def stream_messages(self, body: dict[str, Any], headers: dict[str, str] | None = None) -> AsyncIterator[str]:
        """Anthropic ``/v1/messages`` with ``stream: true``: the answer as Server-Sent Events,
        passed on while the upstream writes it.

        A request that fails before anything reached the client raises its
        :class:`UpstreamError` from the first iteration, so it can still get a proper HTTP
        error; after that, a failure ends the stream with an ``error`` event."""
        return _pump(lambda emit: self._stream(AnthropicShape(), AnthropicRelay, emit, body, headers or {}))

    def stream_chat_completions(self, body: dict[str, Any], headers: dict[str, str] | None = None
                                ) -> AsyncIterator[str]:
        """OpenAI ``/v1/chat/completions`` with ``stream: true`` (see :meth:`stream_messages`)."""
        usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return _pump(lambda emit: self._stream(OpenAIShape(), lambda e: OpenAIRelay(e, usage), emit, body,
                                               headers or {}))

    async def _stream(self, shape: Shape, make_relay: Callable[[Emit], Relay], emit: Emit, body: dict[str, Any],
                      headers: dict[str, str]) -> None:
        self._require(shape.name)
        self.stats["requests"] += 1
        defs = shape.tools(body)
        small = len(defs) < self.defer_threshold or any(d.name in INTERNAL for d in defs)
        mode = "pass" if small else self.mode_for(shape.name, body.get("model"))
        if mode == "auto":
            await self._stream_probe(shape, make_relay, emit, body, headers)
        else:
            await self._stream_mode(shape, make_relay(emit), body, headers, mode)

    async def _stream_probe(self, shape: Shape, make_relay: Callable[[Emit], Relay], emit: Emit,
                            body: dict[str, Any], headers: dict[str, str]) -> None:
        """:meth:`_probe` for a streamed request. The native try is relayed into a buffer, not
        to the client: the client gets it once the upstream has proved it honours deferred
        loading (or the request ended without needing to), and otherwise gets the pinned
        answer, streamed live. The upstream's capability is then known, so later requests
        stream live from the start."""
        model = body.get("model")
        self.stats["native_probes"] += 1
        held: list[str] = []

        async def hold(text: str) -> None:
            held.append(text)

        check = _NativeCheck()
        try:
            await self._live(shape, make_relay(hold), self.rewrite(body), headers, _NativeLive(self, check))
        except NativeUnsupported as e:
            self._learned(model, False, str(e))
        except UpstreamError as e:
            if not self._maybe_unsupported(e):
                raise
            self.stats["native_fallbacks"] += 1
            await self._stream_mode(shape, make_relay(emit), body, headers, "pinned")
            # The pinned request was accepted (a failure after that ends the stream instead of
            # raising), so the rejection was about deferred loading.
            self._learned(model, False, f"rejected the request with HTTP {e.status}: {e.message[:200]}")
            return
        else:
            if check.confirmed:
                self._learned(model, True, "a tool_reference round trip worked")
            for text in held:
                await emit(text)
            return
        self.stats["native_fallbacks"] += 1
        await self._stream_mode(shape, make_relay(emit), body, headers, "pinned")

    async def _stream_mode(self, shape: Shape, relay: Relay, body: dict[str, Any], headers: dict[str, str],
                           mode: str) -> None:
        policy: _Live
        if mode == "pass":  # too few tools for search
            work, policy = self._trimmed_body(body, shape.name), _Live()
        elif mode == "pinned":
            req = self._pinned_setup(shape, body)
            work, policy = req.work, _PinnedLive(self, shape, req)
        elif mode == "inline":
            work, state = self.rewrite_inline(body)
            policy = _InlineLive(self, state)
        else:
            work, policy = self.rewrite(body), _NativeLive(self)
        try:
            await self._live(shape, relay, work, headers, policy)
        except Exception as e:
            if not relay.started:
                raise  # nothing sent yet: the caller answers with a plain HTTP error
            if isinstance(e, UpstreamError):
                log.warning("upstream failed mid-stream: %s", e)
                details = error_details(e, streaming=True)
                err = e.body.get("error") if isinstance(e.body, dict) else None
                provider_type = err.get("type") if isinstance(err, dict) and isinstance(err.get("type"), str) else None
                kind = provider_type or provider_error_type(shape.name, details["fault"], e.status, e.kind)
                await relay.error(kind, str(e), quiver=details)
            else:
                log.exception("streaming failed")
                details = fault_details("quiver_internal")
                kind = provider_error_type(shape.name, "quiver_internal")
                await relay.error(kind, INTERNAL_MESSAGE, quiver=details)

    async def _live(self, shape: Shape, relay: Relay, work: dict[str, Any], headers: dict[str, str],
                    policy: _Live) -> None:
        """The search loop, streamed: every round goes through ``relay``, which passes text on
        at once and asks ``policy`` about each tool call when it is complete."""
        resp: dict[str, Any] = {}
        result: dict[str, Any] = {}
        aborted = False
        for rnd in range(MAX_SEARCH_ROUNDS + 1):
            policy.start_round(rnd, work)
            relay.start_round()
            relay.decide = policy.decide
            relay.on_attempt = policy.begin_attempt
            resp = await self._send_live(work, headers, shape.name, relay)
            aborted = bool(resp.get("quiver"))  # the loop detector cut the answer off
            await relay.close_round(complete=not aborted)
            result = relay.round_result()
            nxt = None if aborted else await policy.follow_up(work, result, last=rnd == MAX_SEARCH_ROUNDS)
            if nxt is None:
                break
            work = nxt
        stop = _stop_reason(shape, resp if aborted else result)
        # Out of rounds with only hidden calls: end in words rather than with nothing.
        no_tools = not aborted and bool(policy.hidden) and not policy.real
        if no_tools:
            if not relay.has_text():
                await relay.text(NO_TOOLS)
            stop = "end_turn" if shape.name == "anthropic" else "stop"
        policy.finish(result, relay, no_tools)
        await relay.finish(stop, result.get("usage"), resp.get("quiver"))

    async def _send_live(self, body: dict[str, Any], headers: dict[str, str], shape: str, relay: Relay
                         ) -> dict[str, Any]:
        async def send(b: dict[str, Any]) -> dict[str, Any]:
            if self.transport:  # tests: a complete answer, relayed as the stream that would carry it
                resp = await self.transport(json.loads(dumps(b)), headers)
                await relay.begin()
                for event, data in message_events(shape, resp):
                    await relay.event(event, data)
                return resp
            return await self.router(shape).complete(b, headers, sink=relay)

        resp = await self._capped({k: v for k, v in body.items() if k not in ("stream", "stream_options")}, shape, send)
        self._account(resp)
        return resp


def _stop_reason(shape: Shape, resp: dict[str, Any]) -> str | None:
    if shape.name == "anthropic":
        return resp.get("stop_reason")
    return ((resp.get("choices") or [{}])[0]).get("finish_reason")


class _Live:
    """What a streamed request does with each round's tool calls. This base hands every call
    to the client and never starts another round (a request too small for tool search)."""

    def start_round(self, rnd: int, work: dict[str, Any]) -> None:
        self.rnd = rnd
        self.work = work
        self.begin_attempt()

    def begin_attempt(self) -> None:
        """An attempt at the current round starts (the first, or a retry or fallback). What an
        earlier attempt decided is dropped: its calls are not in the answer that counts, and
        answering them would make the next upstream request invalid."""
        self.hidden: list[dict[str, Any]] = []  # calls of this attempt the client does not get
        self.real = 0  # calls of this attempt the client gets

    async def decide(self, raw: dict[str, Any]) -> dict[str, Any] | None:
        """A complete tool call -> what the client gets, or None to keep it in the proxy."""
        self.real += 1
        return raw

    async def follow_up(self, work: dict[str, Any], result: dict[str, Any], last: bool) -> dict[str, Any] | None:
        """The next upstream request after this round, or None when this round was the answer."""
        return None

    def finish(self, result: dict[str, Any], relay: Relay, no_tools: bool) -> None:
        """The answer is complete (``result``: its last round as the upstream wrote it)."""


class _NativeLive(_Live):
    def __init__(self, proxy: LoadoutProxy, check: _NativeCheck | None = None) -> None:
        self.proxy = proxy
        self.check = check

    def start_round(self, rnd, work):
        super().start_round(rnd, work)
        if self.check:
            self.check.next_request(work)

    async def decide(self, raw):
        if raw.get("name") == SEARCH_TOOL:
            self.hidden.append(raw)
            return None
        return await super().decide(raw)

    def _searches(self, result):
        return [b for b in result.get("content") or [] if b.get("type") == "tool_use" and b.get("name") == SEARCH_TOOL]

    async def follow_up(self, work, result, last):
        if self.check:
            self.check.calls([b.get("name") for b in result.get("content") or [] if b.get("type") == "tool_use"])
        # A search alongside real calls is dropped: the real calls go to the client (as unstreamed).
        if last or self.real or not self.hidden:
            return None
        return await self.proxy._native_next(work, result.get("content") or [], self._searches(result))


class _InlineLive(_NativeLive):
    def __init__(self, proxy: LoadoutProxy, state: _InlineState) -> None:
        super().__init__(proxy)
        self.state = state

    async def follow_up(self, work, result, last):
        if last or self.real or not self.hidden:
            return None
        return await self.proxy._inline_next(work, result.get("content") or [], self._searches(result), self.state)

    def finish(self, result, relay, no_tools):
        self.proxy._remember_inline(self.state, relay.client_message())


class _PinnedLive(_Live):
    def __init__(self, proxy: LoadoutProxy, shape: Shape, req: _PinnedRequest) -> None:
        self.proxy = proxy
        self.shape = shape
        self.req = req

    def begin_attempt(self):
        super().begin_attempt()
        self.seen: set[str] = set()
        self.verdicts: dict[str, tuple[str, Any]] = {}

    async def decide(self, raw):
        _fix_call_id(raw, self.seen, self.req.prefix, self.rnd, len(self.verdicts))
        call = self.shape.call_of(raw)
        r = self.req
        kind, val = self.verdicts[call.id] = await self.proxy._classify(call, r.by_name, r.pinned, r.cands,
                                                                  self.work["messages"])
        if kind == "internal":
            self.hidden.append(raw)
            return None
        self.real += 1
        return raw if kind == "pass" else self.shape.real_call(call, *val)

    async def follow_up(self, work, result, last):
        if last or self.real or not self.hidden:
            return None
        a_up = self.shape.assistant(result)
        add = [a_up] + self.shape.results([(c["id"], *self.verdicts[c["id"]][1]) for c in self.hidden])
        self.req.hidden += add
        return {**work, "messages": work["messages"] + add}

    def finish(self, result, relay, no_tools):
        # Remember what the upstream saw for the message the client now holds: every round's
        # text (already streamed) and the real calls, keyed by what the client was given.
        a_up = self.shape.assistant(result)
        up_msg = self.shape.map_calls(a_up, lambda c: None if self.verdicts.get(c.id, ("internal",))[0] == "internal"
                                      else c.raw)
        if no_tools:
            up_msg = self.shape.ensure_text(up_msg, NO_TOOLS)
        key = Ledger.key(self.req.prefix, self.shape.canon(relay.client_message()))
        self.proxy.ledger.put(key, Turn(self.req.hidden, up_msg))


_END = object()


class StreamAborted(Exception):
    """A streamed response's task was cancelled by something other than the client leaving."""


async def _pump(run: Callable[[Callable[[str], Awaitable[None]]], Awaitable[None]]) -> AsyncIterator[str]:
    """Run ``run(emit)`` in a task and yield what it emits, as it emits it. An exception from
    ``run`` is raised here; closing the iterator early (the client went away) cancels ``run``,
    which closes the upstream connection."""
    queue: asyncio.Queue[Any] = asyncio.Queue()

    async def emit(text: str) -> None:
        queue.put_nowait(text)

    async def main() -> None:
        # However run() ends, the consumer is told: otherwise it waits on the queue forever and
        # the client's stream never closes.
        try:
            await run(emit)
        except Exception as e:
            queue.put_nowait(e)
        except BaseException as e:  # cancelled from inside run (not by the consumer), or exiting
            queue.put_nowait(e)
            raise
        else:
            queue.put_nowait(_END)

    task = asyncio.create_task(main())
    try:
        while True:
            item = await queue.get()
            if item is _END:
                return
            if isinstance(item, asyncio.CancelledError):
                # Not the consumer's own cancel (that ends this generator first): a failure
                # inside the proxy, reported as one rather than cancelling the caller.
                raise StreamAborted("the response was cancelled inside the proxy") from item
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def sse_from_message(msg: dict[str, Any]):
    """Turn a complete Anthropic message into the streaming events a client expects."""
    for event, data in message_events("anthropic", msg):
        yield sse_text(event, data)


def sse_from_chat_completion(resp: dict[str, Any], include_usage: bool = False):
    """Turn a complete chat completion into the streaming chunks an OpenAI client expects."""
    for _, data in message_events("openai", resp, include_usage):
        yield sse_text("", data, named=False)


def _error_object(raw: Any, default_type: str, default_message: str) -> dict[str, Any]:
    """A provider error object with required ``type`` and ``message`` strings, keeping its
    other fields."""
    err = dict(raw) if isinstance(raw, dict) else {}
    if not isinstance(err.get("type"), str) or not err["type"]:
        err["type"] = default_type
    if not isinstance(err.get("message"), str) or not err["message"]:
        err["message"] = default_message
    return err


def _provider_fault_body(e: UpstreamError, shape: str, status: int, details: dict[str, Any]) -> dict[str, Any]:
    """A provider's own 4xx body with the quiver fault object added. A body that is already a
    valid error envelope for the format is kept (fields and extras intact); anything else is
    wrapped in the format's envelope so the required fields stay valid."""
    body = e.body if isinstance(e.body, dict) else {}
    default_type = provider_error_type(shape, details["fault"], status, e.kind)
    default_message = str(e)
    if shape == "anthropic":
        if body.get("type") == "error" and isinstance(body.get("error"), dict):
            return {**body, "error": _error_object(body["error"], default_type, default_message),
                    "quiver": details}
        raw = body.get("error") if isinstance(body.get("error"), dict) else body
        return {"type": "error", "error": _error_object(raw, default_type, default_message), "quiver": details}
    if isinstance(body.get("error"), dict):
        return {**body, "error": _error_object(body["error"], default_type, default_message),
                "quiver": details}
    return {"error": _error_object(body, default_type, default_message), "quiver": details}


def _error_response(e: UpstreamError, shape: str):
    """An upstream failure in the client's own error format, with the provider's status when
    there was one, Retry-After when the wait is known, and a ``quiver`` fault object."""
    from starlette.responses import JSONResponse

    status = e.status or {"client": 400, "timeout": 504, "rate_limit": 429, "concurrency": 429,
                          "circuit_open": 503}.get(e.kind, 502)
    headers = {"retry-after": str(max(1, round(e.retry_after)))} if e.retry_after is not None else None
    details = error_details(e)
    if e.kind == "client" and e.status is not None and isinstance(e.body, dict):
        return JSONResponse(_provider_fault_body(e, shape, status, details), status_code=status, headers=headers)
    message = str(e)
    if shape == "anthropic":
        etype = provider_error_type("anthropic", details["fault"], status, e.kind)
        body: dict[str, Any] = {"type": "error", "error": {"type": etype, "message": message}, "quiver": details}
        return JSONResponse(body, status_code=status, headers=headers)
    etype = provider_error_type("openai", details["fault"], status, e.kind)
    return JSONResponse({"error": {"type": etype, "message": message}, "quiver": details},
                        status_code=status, headers=headers)


LOOPBACK_NAMES = ("localhost",)


def _host_name(host: str) -> str:
    """The name part of a Host header or URL authority: no port, no IPv6 brackets, lower case."""
    host = host.strip().lower()
    if host.startswith("["):
        return host[1:host.find("]")] if "]" in host else host[1:]
    if host.count(":") == 1:
        host = host.split(":", 1)[0]
    return host.rstrip(".")


def _is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


@dataclass
class RequestGuard:
    """Keeps web pages from driving the proxy through the user's browser.

    The proxy listens on the user's machine and may hold their API key
    (``QUIVER_UPSTREAM_KEY``), so a page the user visits must not be able to send it requests:

    * **Cross-site requests.** A browser marks every request with ``Sec-Fetch-Site`` and,
      for a POST, ``Origin``. A request that is not ``same-origin``/``none`` by
      ``Sec-Fetch-Site``, or carries an ``Origin`` not in ``allowed_origins``, is refused.
      Agent apps, SDKs and curl send neither header.
    * **Requests without a CORS preflight.** A model request must be
      ``Content-Type: application/json``. A page can send ``text/plain`` or a form
      cross-site without asking first; ``application/json`` makes the browser ask (a
      preflight the proxy never grants).
    * **DNS rebinding.** A page on a name that resolves to 127.0.0.1 is same-origin with the
      proxy as far as the browser knows. The ``Host`` header still names the page's domain,
      so a ``Host`` that is a domain name is refused unless it is ``localhost`` or in
      ``allowed_hosts``. IP addresses are accepted: rebinding needs a domain.
    """

    allowed_origins: frozenset[str] = frozenset()  # e.g. "https://my-tool.example", exactly as sent
    allowed_hosts: frozenset[str] = frozenset()  # extra DNS names the proxy is reached by

    def __post_init__(self) -> None:
        self.allowed_origins = frozenset(o.rstrip("/").lower() for o in self.allowed_origins)
        self.allowed_hosts = frozenset(_host_name(h) for h in self.allowed_hosts)

    def refusal(self, method: str, headers: dict[str, str]) -> tuple[int, str] | None:
        """(HTTP status, reason) when the request must be refused, else None. ``headers``:
        lower-case names."""
        host = headers.get("host")
        if host is not None:
            name = _host_name(host)
            if not (_is_ip(name) or name in LOOPBACK_NAMES or name in self.allowed_hosts):
                return 403, (f"Host {host!r} is not allowed. Quiver's proxy answers to localhost and IP "
                             f"addresses; start it with --allow-host {name} to reach it by that name.")
        origin = headers.get("origin")
        if origin is not None and origin.rstrip("/").lower() not in self.allowed_origins:
            return 403, (f"Requests from web pages (Origin {origin!r}) are refused. If this page is yours, "
                         f"start the proxy with --allow-origin {origin}.")
        site = headers.get("sec-fetch-site")
        if site is not None and site not in ("same-origin", "none") and origin is None:
            return 403, f"Cross-site browser requests (Sec-Fetch-Site: {site}) are refused."
        if method == "POST":
            ctype = headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                return 415, f"Content-Type must be application/json, not {ctype or 'missing'!r}."
        return None


def _client_error(status: int, message: str, shape: str, fault: str = "request"):
    from starlette.responses import JSONResponse

    details = fault_details(fault)
    if shape == "anthropic":
        etype = "permission_error" if status == 403 else "invalid_request_error"
        body: dict[str, Any] = {"type": "error", "error": {"type": etype, "message": message}, "quiver": details}
        return JSONResponse(body, status_code=status)
    return JSONResponse({"error": {"type": "invalid_request_error", "code": {403: "forbidden"}.get(status),
                                   "message": message}, "quiver": details}, status_code=status)


def build_app(proxy: LoadoutProxy, guard: RequestGuard | None = None):
    """The proxy's HTTP app. ``guard`` decides which requests are refused before they reach
    the proxy (default: :class:`RequestGuard` with no extra origins or hosts)."""
    from starlette.applications import Starlette
    from starlette.exceptions import HTTPException
    from starlette.requests import Request
    from starlette.responses import JSONResponse, StreamingResponse
    from starlette.routing import Route

    def failure(e: Exception, shape: str):
        if isinstance(e, UpstreamError):
            return _error_response(e, shape)
        log.exception("upstream failed")
        details = fault_details("quiver_internal")
        message = INTERNAL_MESSAGE
        if shape == "anthropic":
            body: dict[str, Any] = {
                "type": "error",
                "error": {"type": provider_error_type("anthropic", "quiver_internal"), "message": message},
                "quiver": details,
            }
            return JSONResponse(body, status_code=502)
        return JSONResponse({"error": {"type": provider_error_type("openai", "quiver_internal"),
                                       "message": message}, "quiver": details}, status_code=502)

    async def route_error(request: Request, exc: HTTPException):
        path = request.url.path
        shape = "anthropic" if path.startswith("/v1/messages") else "openai"
        status = exc.status_code
        details = fault_details("route")
        if status == 404:
            message = (f"No proxy route at {path}. Quiver serves /v1/messages, /v1/chat/completions "
                       f"and /quiver/stats.")
            code = "route_not_found"
        else:
            message = f"Method {request.method} is not allowed at {path}."
            code = "method_not_allowed"
        if shape == "anthropic":
            body: dict[str, Any] = {
                "type": "error",
                "error": {"type": provider_error_type("anthropic", "route", status), "message": message},
                "quiver": details,
            }
        else:
            body = {"error": {"type": "invalid_request_error", "code": code, "message": message},
                    "quiver": details}
        return JSONResponse(body, status_code=status)

    async def live(events: AsyncIterator[str], shape: str):
        # Hold the response until the first event: a request that fails before any output
        # still gets a real HTTP status instead of a 200 stream carrying an error.
        try:
            first = await anext(events)
        except StopAsyncIteration:
            first = ""
        except Exception as e:
            return failure(e, shape)

        async def body():
            try:
                yield first
                async for chunk in events:
                    yield chunk
            finally:
                await events.aclose()

        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={"cache-control": "no-cache", "x-accel-buffering": "no"})

    guard = guard or RequestGuard()

    async def admit(request: Request, shape: str):
        """(body, headers) of an acceptable request, or the response refusing it."""
        headers = {k.lower(): v for k, v in request.headers.items()}
        refused = guard.refusal(request.method, headers)
        if refused:
            log.warning("refused %s %s: %s", request.method, request.url.path, refused[1])
            return None, _client_error(*refused, shape, fault="guard")
        try:
            body = await request.json()
        except ValueError as e:
            return None, _client_error(400, f"The request body is not valid JSON: {e}", shape, fault="request")
        if not isinstance(body, dict):
            return None, _client_error(400, "The request body must be a JSON object.", shape, fault="request")
        return (body, headers), None

    async def messages(request: Request):
        ok, refused = await admit(request, "anthropic")
        if refused:
            return refused
        body, headers = ok
        if body.get("stream"):
            return await live(proxy.stream_messages(body, headers), "anthropic")
        try:
            return JSONResponse(await proxy.messages(body, headers))
        except Exception as e:
            return failure(e, "anthropic")

    async def chat(request: Request):
        ok, refused = await admit(request, "openai")
        if refused:
            return refused
        body, headers = ok
        if body.get("stream"):
            return await live(proxy.stream_chat_completions(body, headers), "openai")
        try:
            return JSONResponse(await proxy.chat_completions(body, headers))
        except Exception as e:
            return failure(e, "openai")

    async def stats(request: Request):
        refused = guard.refusal(request.method, {k.lower(): v for k, v in request.headers.items()})
        if refused:
            return _client_error(*refused, "openai", fault="guard")
        return JSONResponse(proxy.stats)

    return Starlette(routes=[
        Route("/v1/messages", messages, methods=["POST"]),
        Route("/v1/chat/completions", chat, methods=["POST"]),
        Route("/chat/completions", chat, methods=["POST"]),
        Route("/quiver/stats", stats),
    ], exception_handlers={404: route_error, 405: route_error})
