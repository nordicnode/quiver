"""Deterministic result reduction.

Tool *results*, not tool definitions, are where most agent tokens go. The reducer sits
between the upstream server and the model and applies fixed rules, with no model inside:

* JSON is minified and nulls/empties are dropped; optional per-tool field projections
  keep only the fields you name (plus totals and cursors, which are never dropped);
* long lists keep as many leading items as fit and say how many were left out;
* long text keeps its head and tail with an explicit marker in between;
* large binary content becomes a one-line placeholder.

Whenever anything is cut, the full original is stored and the model gets a handle it can
page through or grep with ``quiver_result``. A truncated result always says it was
truncated: a silent cut is a lie the model will build on.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from quiver.text import tokenize

ALWAYS_KEEP = {"total", "total_count", "count", "next", "next_cursor", "cursor", "has_more", "truncated", "page"}
BINARY_LIMIT = 64_000  # characters of base64
MIN_BLOCK = 200  # a text block with less budget than this is left out rather than cut to a stub


def _allot(sizes: list[int], budget: int) -> list[int]:
    """Share ``budget`` across blocks fairly (water-filling): small blocks get what they need,
    the rest split what is left. The allowances never sum to more than ``budget``."""
    out = [0] * len(sizes)
    remaining = budget
    order = sorted(range(len(sizes)), key=lambda i: sizes[i])
    for k, i in enumerate(order):
        share = remaining // (len(sizes) - k)
        out[i] = min(sizes[i], share)
        remaining -= out[i]
    return out


@dataclass
class ReducePolicy:
    budget_chars: int = 12_000
    fields: list[str] | None = None  # projection for list items / objects
    max_items: int | None = None
    drop_empty: bool = True


@dataclass
class Reduced:
    content: list[dict[str, Any]]
    structured: Any = None
    handle: str | None = None
    original_chars: int = 0
    reduced_chars: int = 0
    notes: list[str] = field(default_factory=list)


class ResultStore:
    """Full results, kept so the model can fetch what was cut. Files expire after ``ttl`` seconds.

    Results can hold anything a tool returned, secrets included, so the directory is private
    to the user (0700), every file is created 0600, and expired files are removed at startup
    as well as on every write.
    """

    def __init__(self, root: Path | None, ttl: int = 86_400) -> None:
        self.root = root
        self.ttl = ttl
        self._mem: dict[str, str] = {}
        if self.root and self.root.exists():
            self._private_dir()
            self._gc()

    def _private_dir(self) -> None:
        assert self.root is not None
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.root.stat().st_mode & 0o077:
            os.chmod(self.root, 0o700)

    def put(self, payload: str) -> str:
        h = "r_" + secrets.token_hex(5)
        if self.root:
            self._private_dir()
            fd = os.open(self.root / f"{h}.txt", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            self._gc()
        else:
            self._mem[h] = payload
        return h

    def get(self, handle: str) -> str | None:
        if not handle.startswith("r_") or not handle[2:].isalnum():
            return None
        if self.root:
            p = self.root / f"{handle}.txt"
            return p.read_text(encoding="utf-8") if p.exists() else None
        return self._mem.get(handle)

    def _gc(self) -> None:
        cutoff = time.time() - self.ttl
        for p in self.root.glob("r_*.txt"):  # type: ignore[union-attr]
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink(missing_ok=True)
            except FileNotFoundError:
                continue


def _prune(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            v = _prune(v)
            if (v is None or v == "" or v == [] or v == {}) and k not in ALWAYS_KEEP:
                continue
            out[k] = v
        return out
    if isinstance(obj, list):
        return [_prune(v) for v in obj]
    return obj


def _project(obj: Any, fields: list[str]) -> Any:
    def pick(d: dict) -> dict:
        out = {}
        for f in fields:
            cur: Any = d
            ok = True
            for part in f.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    ok = False
                    break
            if ok:
                out[f] = cur
        return out

    if isinstance(obj, list):
        return [pick(x) if isinstance(x, dict) else x for x in obj]
    if isinstance(obj, dict):
        lists = {k: v for k, v in obj.items() if isinstance(v, list) and v and isinstance(v[0], dict)}
        if lists:
            out = {k: v for k, v in obj.items() if k in ALWAYS_KEEP}
            for k, v in lists.items():
                out[k] = [pick(x) for x in v]
            return out
        return {**pick(obj), **{k: v for k, v in obj.items() if k in ALWAYS_KEEP}}
    return obj


def _dump(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, default=str)


def _fit_list(items: list, budget: int, max_items: int | None) -> tuple[list, int]:
    out, used = [], 2
    limit = max_items if max_items is not None else len(items)
    for it in items[:limit]:
        s = len(_dump(it)) + 1
        if used + s > budget and out:
            break
        out.append(it)
        used += s
    return out, len(items) - len(out)


def _reduce_json(obj: Any, policy: ReducePolicy, budget: int) -> tuple[Any, list[str]]:
    notes: list[str] = []
    if policy.drop_empty:
        obj = _prune(obj)
    if policy.fields:
        obj = _project(obj, policy.fields)
    if isinstance(obj, list):
        kept, dropped = _fit_list(obj, budget, policy.max_items)
        if dropped:
            notes.append(f"showing {len(kept)} of {len(obj)} items")
        return kept, notes
    if isinstance(obj, dict) and len(_dump(obj)) > budget:
        out = {}
        lists = sorted(((k, v) for k, v in obj.items() if isinstance(v, list)), key=lambda kv: -len(_dump(kv[1])))
        scalars = {k: v for k, v in obj.items() if not isinstance(v, list)}
        out.update(scalars)
        remaining = budget - len(_dump(scalars))
        share = max(200, remaining // max(1, len(lists)))
        for k, v in lists:
            kept, dropped = _fit_list(v, share, policy.max_items)
            out[k] = kept
            if dropped:
                notes.append(f"{k}: showing {len(kept)} of {len(v)} items")
        return out, notes
    return obj, notes


def _readable(content: list[dict[str, Any]], structured: Any) -> str:
    """The stored copy: text blocks as text, JSON pretty-printed one field per line (greppable)."""
    parts = []
    for block in content:
        if block.get("type") == "text":
            t = block.get("text", "")
            try:
                parts.append(json.dumps(json.loads(t), indent=1, ensure_ascii=False))
            except ValueError:
                parts.append(t)
        else:
            parts.append(_dump(block))
    if structured is not None:
        parts.append(json.dumps(structured, indent=1, ensure_ascii=False, default=str))
    return "\n\n".join(parts)


def _cut_text(text: str, budget: int) -> str:
    head = int(budget * 0.75)
    tail = int(budget * 0.2)
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n[... {omitted:,} characters omitted ...]\n\n{text[-tail:]}"


class Reducer:
    def __init__(self, store: ResultStore, default: ReducePolicy | None = None) -> None:
        self.store = store
        self.default = default or ReducePolicy()
        self.policies: dict[str, ReducePolicy] = {}

    def policy_for(self, tool: str) -> ReducePolicy:
        return self.policies.get(tool, self.default)

    def reduce(self, tool: str, content: list[dict[str, Any]], structured: Any = None) -> Reduced:
        policy = self.policy_for(tool)
        original = _dump(content) + (_dump(structured) if structured is not None else "")
        total = len(original)
        # The budget is for the whole result: text blocks share it, however many there are.
        text_idx = [i for i, c in enumerate(content) if c.get("type") == "text"]
        allowance = dict(zip(text_idx, _allot([len(content[i].get("text", "")) for i in text_idx],
                                              policy.budget_chars), strict=True))
        out: list[dict[str, Any]] = []
        notes: list[str] = []
        cut = False
        dropped = 0
        for idx, block in enumerate(content):
            t = block.get("type")
            budget = allowance.get(idx, policy.budget_chars)
            if t == "text" and budget < len(block.get("text", "")) and budget < MIN_BLOCK:
                dropped += 1
                cut = True
                continue
            if t == "text":
                text = block.get("text", "")
                parsed: Any = None
                stripped = text.strip()
                if stripped[:1] in "[{":
                    try:
                        parsed = json.loads(stripped)
                    except ValueError:
                        parsed = None
                if parsed is not None:
                    reduced, n = _reduce_json(parsed, policy, budget)
                    s = _dump(reduced)
                    if len(s) > budget:
                        s = _cut_text(s, budget)
                        n.append("JSON cut to fit")
                    if n or policy.fields:
                        cut = cut or bool(n) or len(s) < len(stripped)
                    notes.extend(n)
                    out.append({"type": "text", "text": s})
                elif len(text) > budget:
                    out.append({"type": "text", "text": _cut_text(text, budget)})
                    notes.append("text cut to fit")
                    cut = True
                else:
                    out.append(block)
            elif t in ("image", "audio") and len(block.get("data", "")) > BINARY_LIMIT:
                kb = len(block.get("data", "")) * 3 // 4 // 1024
                out.append({"type": "text", "text": f"[{t} {block.get('mimeType', '')} ~{kb} KB omitted]"})
                notes.append(f"{t} omitted")
                cut = True
            elif t == "resource" and len(_dump(block)) > budget:
                res = block.get("resource", {})
                out.append({"type": "text", "text": f"[resource {res.get('uri', '')} omitted, {len(_dump(block)):,} chars]"})
                notes.append("embedded resource omitted")
                cut = True
            else:
                out.append(block)

        if dropped:
            notes.append(f"{dropped} more text block(s) left out")
        new_structured = structured
        if structured is not None:
            reduced, n = _reduce_json(structured, policy, policy.budget_chars)
            if n:
                cut = True
                notes.extend(n)
            new_structured = reduced

        handle = None
        if cut:
            handle = self.store.put(_readable(content, structured))
            note = "; ".join(dict.fromkeys(notes)) or "reduced"
            out.append(
                {
                    "type": "text",
                    "text": f"[quiver: result reduced ({note}). Full result: {total:,} chars, handle "
                    f"{handle}. Call quiver_result with this handle to page through it or search it.]",
                }
            )
        reduced_chars = len(_dump(out)) + (len(_dump(new_structured)) if new_structured is not None else 0)
        return Reduced(out, new_structured, handle, total, reduced_chars, notes)

    def fetch(self, handle: str, offset: int = 0, length: int = 12_000, grep: str | None = None) -> str:
        full = self.store.get(handle)
        if full is None:
            return f"No stored result with handle {handle!r} (results expire after a day)."
        if grep:
            want = set(tokenize(grep, drop_stopwords=False))
            all_lines = full.splitlines()
            lines = [ln for ln in all_lines if want <= set(tokenize(ln, drop_stopwords=False))]
            if not lines:  # no line has every word: fall back to lines with any of them
                lines = [ln for ln in all_lines if want & set(tokenize(ln, drop_stopwords=False))]
            body = "\n".join(lines)
            return body[:length] + (f"\n[... {len(body) - length:,} more matching chars]" if len(body) > length else "")
        chunk = full[offset : offset + length]
        rest = len(full) - offset - len(chunk)
        tail = f"\n[... {rest:,} chars remain; next offset {offset + len(chunk)}]" if rest > 0 else "\n[end of result]"
        return chunk + tail
