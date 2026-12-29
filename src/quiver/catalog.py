"""The catalog: every tool of every upstream server, under one stable name each."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

# DeepSeek Chat Completions allows ^[a-zA-Z0-9_-]+$ and at most 64 characters; OpenAI the same.
MAX_NAME = 64
SEP = "__"
_BAD = re.compile(r"[^A-Za-z0-9_-]+")


def qualify(server: str, tool: str) -> str:
    """Stable, provider-safe exposed name for ``tool`` on ``server``."""
    name = f"{_BAD.sub('-', server)}{SEP}{_BAD.sub('-', tool)}"
    if len(name) <= MAX_NAME:
        return name
    digest = hashlib.sha1(name.encode()).hexdigest()[:8]
    return f"{name[: MAX_NAME - 9]}_{digest}"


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

    @property
    def qualified(self) -> str:
        return qualify(self.server, self.name)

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
    """All known tools, keyed by qualified name. Order is stable (insertion order)."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolRecord] = {}

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self):
        return iter(self._tools.values())

    def __contains__(self, qname: str) -> bool:
        return qname in self._tools

    def add(self, rec: ToolRecord) -> None:
        self._tools[rec.qualified] = rec

    def replace_server(self, server: str, records: list[ToolRecord]) -> None:
        for q in [q for q, r in self._tools.items() if r.server == server]:
            del self._tools[q]
        for r in records:
            self.add(r)

    def get(self, qname: str) -> ToolRecord | None:
        return self._tools.get(qname)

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
                rec = self._tools.get(qualify(s, t))
                if rec:
                    return rec
        bare = [r for r in self._tools.values() if r.name == name]
        return bare[0] if len(bare) == 1 else None
