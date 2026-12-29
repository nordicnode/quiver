"""Pinned mode: tool loading that never changes the tools array.

Every provider renders the ``tools`` array at the very start of the prompt, so editing it in
the middle of a conversation throws away the whole cached prompt. Pinned mode keeps the array
fixed for the life of the conversation:

* the array is ``quiver_search_tools``, a stable dispatcher ``quiver_call(name, arguments)``
  and the client's core tools, serialised canonically (see :func:`canonical`);
* a search is answered in the *message stream*: the found tools' slim schemas come back as
  the tool result text, which only ever appends to the prompt;
* the model runs a found tool with ``quiver_call``. The proxy checks the arguments against
  the tool's schema (a bad call is answered with the schema and retried inside the proxy) and
  hands the client an ordinary call of the real tool. The client never sees ``quiver_call``
  or the search turns;
* on the client's next turn its history holds the real calls. :class:`Ledger` remembers, for
  every assistant message the client was given, exactly what the upstream saw (the hidden
  search turns before it and the ``quiver_call`` form of the message), keyed by the content
  of the conversation up to that point. Replaying from the ledger makes every upstream
  request a byte-prefix extension of the previous one.

The ledger is content-addressed, not keyed by a session id: two conversations that are
identical up to an assistant message share the same upstream prefix, which is exactly what
a provider's prefix cache wants. When a message is not in the ledger (the proxy restarted,
or the client edited its history), the message is translated deterministically instead, so
the prompt is still well-formed and stays stable from then on.

Two wire shapes are supported through small adapters: Anthropic ``/v1/messages`` and OpenAI
``/v1/chat/completions``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

SEARCH_TOOL = "quiver_search_tools"
CALL_TOOL = "quiver_call"
INTERNAL = (SEARCH_TOOL, CALL_TOOL)


# ---------------------------------------------------------------- canonical serialisation

def canonical(obj: Any) -> Any:
    """The same value with every mapping's keys in sorted order (recursively).

    JSON objects are serialised in insertion order, so two equal catalogs built in a
    different order would otherwise produce different bytes and different cached prefixes.
    """
    if isinstance(obj, dict):
        return {k: canonical(obj[k]) for k in sorted(obj)}
    if isinstance(obj, list):
        return [canonical(v) for v in obj]
    return obj


def dumps(obj: Any) -> str:
    """Canonical JSON text: sorted keys, no insignificant whitespace, UTF-8 kept as is."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _h(*parts: str) -> str:
    d = hashlib.blake2b(digest_size=16)
    for p in parts:
        d.update(p.encode())
        d.update(b"\x00")
    return d.hexdigest()


# ---------------------------------------------------------------- tool calls

@dataclass
class Call:
    """One tool call in an assistant message, whatever the wire shape."""

    id: str
    name: str
    args: Any  # parsed arguments (dict when well-formed); None when the JSON did not parse
    raw: Any = None  # the block / tool_call object as the upstream produced it


@dataclass
class ToolDef:
    name: str
    description: str
    input_schema: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict)
    server_tool: bool = False  # a provider-run tool (Anthropic "web_search" etc.): always passed through


class Shape:
    """Adapter between one wire format and the shape-free pinned loop."""

    name = "base"

    def tools(self, body: dict[str, Any]) -> list[ToolDef]:
        raise NotImplementedError

    def make_tool(self, name: str, description: str, schema: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def seed(self, body: dict[str, Any]) -> str:
        """What precedes the messages (and is not a message) in the prompt."""
        return ""

    def assistant(self, resp: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def is_assistant(self, msg: dict[str, Any]) -> bool:
        return msg.get("role") == "assistant"

    def calls(self, msg: dict[str, Any]) -> list[Call]:
        raise NotImplementedError

    def call_of(self, raw: dict[str, Any]) -> Call:
        """One raw tool call (an Anthropic ``tool_use`` block or an OpenAI ``tool_calls`` entry)."""
        raise NotImplementedError

    def map_calls(self, msg: dict[str, Any], fn) -> dict[str, Any]:
        """``msg`` with each tool call replaced by ``fn(call)`` (a raw call, or None to drop it),
        in place; everything else in the message is kept."""
        raise NotImplementedError

    def real_call(self, call: Call, name: str, args: dict[str, Any]) -> Any:
        raise NotImplementedError

    def dispatch_call(self, call: Call, name: str, args: Any) -> Any:
        raise NotImplementedError

    def results(self, items: list[tuple[str, str, bool]]) -> list[dict[str, Any]]:
        """Messages carrying tool results: (call id, text, is_error)."""
        raise NotImplementedError

    def response(self, resp: dict[str, Any], msg: dict[str, Any], stop: str | None = None) -> dict[str, Any]:
        raise NotImplementedError

    def ensure_text(self, msg: dict[str, Any], text: str) -> dict[str, Any]:
        """``msg`` with ``text`` as its words when it has none (so it is never empty)."""
        raise NotImplementedError

    def with_earlier_text(self, msg: dict[str, Any], earlier: list[dict[str, Any]]) -> dict[str, Any]:
        """``msg`` with the words of ``earlier`` assistant messages (rounds the client never
        saw, such as a hidden search) put before its own, as a streamed answer carries them."""
        raise NotImplementedError

    def canon(self, msg: dict[str, Any]) -> str:
        """A form of a message that survives a client re-serialising it."""
        raise NotImplementedError

    def tool_choice(self, choice: Any, pinned: set[str]) -> Any:
        return choice


class AnthropicShape(Shape):
    name = "anthropic"

    def tools(self, body):
        out = []
        for t in body.get("tools") or []:
            server = "type" in t and t.get("type") not in ("custom", None)
            out.append(ToolDef(t.get("name", ""), t.get("description", "") or "",
                               t.get("input_schema") or {"type": "object", "properties": {}}, t, server))
        return out

    def make_tool(self, name, description, schema):
        return {"name": name, "description": description, "input_schema": schema}

    def seed(self, body):
        return dumps(_strip_cache_control(body.get("system")))

    def assistant(self, resp):
        return {"role": "assistant", "content": copy.deepcopy(resp.get("content") or [])}

    def calls(self, msg):
        c = msg.get("content")
        if not isinstance(c, list):
            return []
        return [Call(b.get("id", ""), b.get("name", ""), b.get("input") if isinstance(b.get("input"), dict) else None, b)
                for b in c if isinstance(b, dict) and b.get("type") == "tool_use"]

    def call_of(self, raw):
        return self.calls({"content": [raw]})[0]

    def map_calls(self, msg, fn):
        if not isinstance(msg.get("content"), list):
            return dict(msg)
        content = []
        for b in msg.get("content") or []:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                (call,) = self.calls({"content": [b]})
                new = fn(call)
                if new is not None:
                    content.append(new)
            else:
                content.append(b)
        return {**msg, "content": content}

    def real_call(self, call, name, args):
        return {"type": "tool_use", "id": call.id, "name": name, "input": args}

    def dispatch_call(self, call, name, args):
        return {"type": "tool_use", "id": call.id, "name": CALL_TOOL, "input": {"name": name, "arguments": args}}

    def results(self, items):
        blocks = []
        for cid, text, err in items:
            b: dict[str, Any] = {"type": "tool_result", "tool_use_id": cid, "content": text}
            if err:
                b["is_error"] = True
            blocks.append(b)
        return [{"role": "user", "content": blocks}]

    def response(self, resp, msg, stop=None):
        out = {**resp, "content": msg["content"]}
        if stop:
            out["stop_reason"] = stop
        return out

    def ensure_text(self, msg, text):
        content = list(msg.get("content") or [])
        if not any(isinstance(b, dict) and b.get("type") == "text" and b.get("text") for b in content):
            content.append({"type": "text", "text": text})
        return {**msg, "content": content}

    def with_earlier_text(self, msg, earlier):
        texts = [b for m in earlier for b in m.get("content") or []
                 if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
        return {**msg, "content": copy.deepcopy(texts) + list(msg.get("content") or [])} if texts else msg

    def canon(self, msg):
        c = msg.get("content")
        if isinstance(c, str):
            c = [{"type": "text", "text": c}]
        return dumps({"role": msg.get("role"), "content": _strip_cache_control(c)})

    def tool_choice(self, choice, pinned):
        if isinstance(choice, dict) and choice.get("type") == "tool" and choice.get("name") not in pinned:
            return {**choice, "name": CALL_TOOL}
        return choice


class OpenAIShape(Shape):
    name = "openai"

    def tools(self, body):
        out = []
        for t in body.get("tools") or []:
            f = t.get("function") or {}
            if t.get("type", "function") != "function":
                out.append(ToolDef(t.get("name", t.get("type", "")), "", {}, t, True))
                continue
            out.append(ToolDef(f.get("name", ""), f.get("description", "") or "",
                               f.get("parameters") or {"type": "object", "properties": {}}, t))
        return out

    def make_tool(self, name, description, schema):
        return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}

    def assistant(self, resp):
        m = ((resp.get("choices") or [{}])[0].get("message")) or {}
        out: dict[str, Any] = {"role": "assistant", "content": m.get("content")}
        if m.get("tool_calls"):
            out["tool_calls"] = copy.deepcopy(m["tool_calls"])
        return out

    def calls(self, msg):
        out = []
        for tc in msg.get("tool_calls") or []:
            f = tc.get("function") or {}
            raw = f.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = None
            if raw in (None, ""):
                args = {}
            out.append(Call(tc.get("id", ""), f.get("name", ""), args if isinstance(args, dict) else None, tc))
        return out

    def call_of(self, raw):
        return self.calls({"tool_calls": [raw]})[0]

    def map_calls(self, msg, fn):
        out = {k: v for k, v in msg.items() if k != "tool_calls"}
        calls = [new for c in self.calls(msg) if (new := fn(c)) is not None]
        if calls:
            out["tool_calls"] = calls
        return out

    def real_call(self, call, name, args):
        return {"id": call.id, "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}

    def dispatch_call(self, call, name, args):
        return {"id": call.id, "type": "function",
                "function": {"name": CALL_TOOL, "arguments": dumps({"name": name, "arguments": args})}}

    def results(self, items):
        return [{"role": "tool", "tool_call_id": cid, "content": text} for cid, text, _ in items]

    def response(self, resp, msg, stop=None):
        out = copy.deepcopy(resp)
        choice = (out.get("choices") or [{}])[0]
        choice["message"] = {**(choice.get("message") or {}), **msg}
        if "tool_calls" not in msg:
            choice["message"].pop("tool_calls", None)
        if stop:
            choice["finish_reason"] = stop
        out["choices"] = [choice] + (out.get("choices") or [])[1:]
        return out

    def ensure_text(self, msg, text):
        return msg if msg.get("content") else {**msg, "content": text}

    def with_earlier_text(self, msg, earlier):
        def words(m: dict[str, Any]) -> str:
            c = m.get("content")
            if isinstance(c, list):
                return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            return c or ""

        before = "".join(words(m) for m in earlier)
        return {**msg, "content": before + words(msg)} if before else msg

    def canon(self, msg):
        role = msg.get("role")
        content = msg.get("content")
        # [{"type": "text", "text": ...}] is the same message as "..."
        if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
            content = "".join(p.get("text", "") for p in content)
        d: dict[str, Any] = {"role": role, "content": content or ""}
        if role == "assistant":
            d["tool_calls"] = [[c.id, c.name, c.args] for c in self.calls(msg)]
        if role == "tool":
            d["tool_call_id"] = msg.get("tool_call_id")
        if msg.get("name"):
            d["name"] = msg["name"]
        return dumps(d)

    def tool_choice(self, choice, pinned):
        if isinstance(choice, dict) and (choice.get("function") or {}).get("name") not in pinned | {None}:
            return {"type": "function", "function": {"name": CALL_TOOL}}
        return choice


def _strip_cache_control(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_cache_control(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [_strip_cache_control(v) for v in obj]
    return obj


# ---------------------------------------------------------------- ledger

@dataclass
class Turn:
    before: list[dict[str, Any]]  # hidden upstream messages (search turns, self-healing retries)
    assistant: dict[str, Any]  # the assistant message exactly as the upstream will see it again


class Ledger:
    """What the upstream saw for each assistant message the client was given (LRU).

    Bounded by entries and by size: a turn holds its hidden search answers, schemas included,
    so a long-lived proxy would otherwise grow to gigabytes. ``max_bytes`` counts each turn as
    the length of its canonical JSON, measured once when it is stored."""

    def __init__(self, capacity: int = 20_000, max_bytes: int = 256 << 20) -> None:
        self.capacity = capacity
        self.max_bytes = max_bytes
        self._turns: OrderedDict[str, tuple[Turn, int]] = OrderedDict()
        self.bytes = 0

    @staticmethod
    def key(prefix: str, assistant_canon: str) -> str:
        return _h(prefix, assistant_canon)

    def get(self, key: str) -> Turn | None:
        hit = self._turns.get(key)
        if hit is None:
            return None
        self._turns.move_to_end(key)
        return hit[0]

    def put(self, key: str, turn: Turn) -> None:
        size = len(dumps([turn.before, turn.assistant]))
        old = self._turns.pop(key, None)
        if old is not None:
            self.bytes -= old[1]
        self._turns[key] = (turn, size)
        self.bytes += size
        while self._turns and (len(self._turns) > self.capacity or self.bytes > self.max_bytes):
            _, (_, n) = self._turns.popitem(last=False)
            self.bytes -= n

    def turns(self) -> list[Turn]:
        """Every turn held, oldest first."""
        return [t for t, _ in self._turns.values()]

    def __len__(self) -> int:
        return len(self._turns)


def chain(prev: str, part: str) -> str:
    return _h(prev, part)


# ---------------------------------------------------------------- argument validation

_UNUSABLE_LOGGED: set[str] = set()


def _offline_registry() -> Any:
    """An empty ``referencing`` registry with no retrieval: a ``$ref`` is resolved only inside
    the schema itself. jsonschema otherwise fetches remote ``$ref`` URLs, which a tool schema
    must never make the proxy do. None with a jsonschema too old to take a registry."""
    try:
        import referencing
    except ImportError:  # pragma: no cover - jsonschema >= 4.18 depends on it
        return None
    return referencing.Registry()


def validate(schema: dict[str, Any], args: Any, limit: int = 4) -> list[str]:
    """Problems with ``args`` against a JSON Schema, in plain words; [] when they fit.

    A schema that cannot be used (malformed, or a ``$ref`` that does not resolve inside it) is
    the tool's problem, not the model's: the call is let through, and the schema is logged once."""
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    try:
        import jsonschema
    except ImportError:  # pragma: no cover - jsonschema ships with the MCP SDK
        req = (schema or {}).get("required") or []
        return [f"'{p}' is a required property" for p in req if p not in args]
    schema = schema or {}
    try:
        cls = jsonschema.validators.validator_for(schema)
        cls.check_schema(schema)
    except jsonschema.SchemaError:
        return []
    registry = _offline_registry()
    validator = cls(schema, registry=registry) if registry is not None else cls(schema)
    try:
        errs = sorted(validator.iter_errors(args), key=lambda e: list(e.absolute_path))
    except Exception as e:  # an unresolvable $ref (referencing.Unresolvable and jsonschema's wrapper)
        key = hashlib.sha256(dumps(schema).encode()).hexdigest()
        if key not in _UNUSABLE_LOGGED and len(_UNUSABLE_LOGGED) < 10_000:
            _UNUSABLE_LOGGED.add(key)
            log.warning("a tool's input schema cannot be used to check arguments (%s); its calls go through "
                        "unchecked", e)
        return []
    out = []
    for e in errs[:limit]:
        where = "/".join(str(p) for p in e.absolute_path)
        out.append(f"{where}: {e.message}" if where else e.message)
    return out
