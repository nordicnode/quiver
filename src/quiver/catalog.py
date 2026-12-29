"""The catalog: every tool of every upstream server, under one stable name each."""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# DeepSeek Chat Completions allows ^[a-zA-Z0-9_-]+$ and at most 64 characters; OpenAI the same.
MAX_NAME = 64
SEP = "__"
_BAD = re.compile(r"[^A-Za-z0-9_-]+")
# A server part that can't be confused with the separator: no "__", no "_" at either end.
_CLEAN_SERVER = re.compile(r"[A-Za-z0-9-]+(?:_[A-Za-z0-9-]+)*")
_CLEAN_TOOL = re.compile(r"[A-Za-z0-9_-]+")
_TAG = 10  # hex digits of the hash that marks an escaped name
_VERSIONS = itertools.count(1)  # process-wide, so a version is never reused by another catalog


def _tag(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()[:_TAG]


def qualify(server: str, tool: str) -> str:
    """Stable, provider-safe exposed name for ``tool`` on ``server``.

    Names that are already safe come out as ``server__tool``, and that mapping is injective:
    the server part never contains ``__`` or ends in ``_``, so the first ``__`` is always the
    separator. Any other pair (characters outside ``[A-Za-z0-9_-]``, a ``__`` in the server
    name, or a name too long for the 64-character limit) is sanitised and tagged with a hash of
    the *original* pair, so ``get.issue`` and ``get-issue`` stay distinct. A hash can still be
    forged on purpose; :meth:`Catalog.add` detects any remaining collision and never lets one
    tool shadow another.
    """
    name = f"{server}{SEP}{tool}"
    if _CLEAN_SERVER.fullmatch(server) and _CLEAN_TOOL.fullmatch(tool) and len(name) <= MAX_NAME:
        return name
    s = re.sub(r"_{2,}", "_", _BAD.sub("-", server)).strip("_") or "server"
    t = _BAD.sub("-", tool) or "tool"
    body = f"{s}{SEP}{t}"[: MAX_NAME - _TAG - 1]
    return f"{body}_{_tag(server, tool)}"


@dataclass
class ToolRecord:
    server: str
    name: str  # the upstream's own name
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    output_schema: dict[str, Any] | None = None
    annotations: dict[str, Any] | None = None
    title: str | None = None
    # Extra retrieval text: synthetic example requests, a rewritten description (doc expansion).
    expansions: list[str] = field(default_factory=list)
    # Set by Catalog.add only when qualify()'s name was already taken by another tool.
    exposed_name: str | None = field(default=None, compare=False, repr=False)

    @property
    def qualified(self) -> str:
        return self.exposed_name or qualify(self.server, self.name)

    @property
    def param_names(self) -> list[str]:
        props = (self.input_schema or {}).get("properties") or {}
        return list(props.keys())

    @property
    def read_only(self) -> bool | None:
        if not self.annotations:
            return None
        v = self.annotations.get("readOnlyHint")
        return None if v is None else bool(v)

    def fingerprint(self) -> str:
        """Changes when anything the model sees changes (used for rug-pull detection and caching)."""
        blob = json.dumps(
            [self.server, self.name, self.description, self.input_schema, self.output_schema],
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def param_descriptions(self) -> str:
        props = (self.input_schema or {}).get("properties") or {}
        parts = []
        for k, v in props.items():
            if isinstance(v, dict) and v.get("description"):
                parts.append(f"{k}: {v['description']}")
        return " ".join(parts)

    def one_line(self, limit: int = 160) -> str:
        d = " ".join((self.description or "").split())
        first = re.split(r"(?<=[.!?])\s", d, maxsplit=1)[0] if d else ""
        return first if len(first) <= limit else first[: limit - 1] + "\u2026"


class Catalog:
    """All known tools, keyed by qualified name. Order is stable (insertion order).

    Every (server, tool) pair gets its own exposed name: a collision is logged and the tool
    whose name is not its natural ``server__tool`` gets a deterministic alternative, so no tool
    is ever silently overwritten by another one.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolRecord] = {}
        self._origin: dict[tuple[str, str], str] = {}  # (server, upstream name) -> exposed name
        self.collisions: list[tuple[str, tuple[str, str], tuple[str, str]]] = []
        self.version = next(_VERSIONS)

    def _bump(self) -> None:
        """A new version after every change. Caches of anything derived from a catalog key on
        ``catalog.version``: unlike ``id(catalog)`` it is never shared by two catalogs, and
        unlike ``len`` it changes when a tool is replaced."""
        self.version = next(_VERSIONS)

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self):
        return iter(self._tools.values())

    def __contains__(self, qname: str) -> bool:
        return qname in self._tools

    def add(self, rec: ToolRecord) -> None:
        self._bump()
        key = (rec.server, rec.name)
        if key in self._origin:  # the same tool again: an update, not a collision
            del self._tools[self._origin.pop(key)]
        rec.exposed_name = None
        q = rec.qualified
        holder = self._tools.get(q)
        if holder is None:
            self._place(q, rec)
            return
        hkey = (holder.server, holder.name)
        self.collisions.append((q, hkey, key))
        natural = q == f"{rec.server}{SEP}{rec.name}"
        holder_natural = q == f"{holder.server}{SEP}{holder.name}"
        if natural and not holder_natural:  # a name a tool owns outright beats a derived one
            del self._tools[q]
            moved = self._alternative(q, holder)
            log.warning("tool name collision on %s: %s/%s keeps it, %s/%s is renamed %s",
                        q, rec.server, rec.name, holder.server, holder.name, moved)
            self._place(q, rec)
        else:
            alt = self._alternative(q, rec)
            log.warning("tool name collision on %s: %s/%s keeps it, %s/%s is renamed %s",
                        q, holder.server, holder.name, rec.server, rec.name, alt)

    def _alternative(self, q: str, rec: ToolRecord) -> str:
        n = 0
        while True:
            alt = f"{q[: MAX_NAME - _TAG - 1]}_{_tag(rec.server, rec.name, str(n))}"
            if alt not in self._tools:
                rec.exposed_name = alt
                self._place(alt, rec)
                return alt
            n += 1

    def _place(self, q: str, rec: ToolRecord) -> None:
        self._tools[q] = rec
        self._origin[(rec.server, rec.name)] = q

    def replace_server(self, server: str, records: list[ToolRecord]) -> None:
        self._bump()
        for key in [k for k in self._origin if k[0] == server]:
            del self._tools[self._origin.pop(key)]
        for r in records:
            self.add(r)

    def get(self, qname: str) -> ToolRecord | None:
        return self._tools.get(qname)

    def lookup(self, server: str, tool: str) -> ToolRecord | None:
        """The tool by its server's configured name and its upstream name."""
        q = self._origin.get((server, tool))
        return self._tools.get(q) if q else None

    def names(self) -> list[str]:
        return list(self._tools)

    def servers(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self._tools.values():
            out[r.server] = out.get(r.server, 0) + 1
        return out

    def resolve(self, name: str) -> ToolRecord | None:
        """Accept the qualified name, ``server.tool``, ``server/tool`` or a unique bare tool name."""
        if name in self._tools:
            return self._tools[name]
        for sep in (".", "/", ":"):
            if sep in name:
                s, t = name.split(sep, 1)
                rec = self.lookup(s, t)
                if rec:
                    return rec
        bare = [r for r in self._tools.values() if r.name == name]
        return bare[0] if len(bare) == 1 else None
