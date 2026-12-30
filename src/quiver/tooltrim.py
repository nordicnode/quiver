"""Query-aware trimming of tool results on the way out of the model proxy.

The gateway trims results before the model sees them; the proxy forwards the client's
conversation, so a huge tool result would otherwise ride along in every later upstream
request. This module trims oversized tool-result text deterministically, relative to the
user task that led to it:

* JSON keeps its structure: lists keep their head, tail and the items most relevant to the
  query; objects keep their fields and trim large values; every cut is marked;
* text (logs, HTML, tables) keeps head and tail lines and the lines most relevant to the
  query, in their original order, with a marker for every omitted gap;
* a single huge line (minified HTML/JSON) is split into chunks and treated the same way.

Relevance is a BM25-style IDF-weighted overlap of the query's tokens (``quiver.text``
tokenizer) with each item/line/chunk. The same text, query and budget always give the same
bytes, and the query for a tool result is the latest user text *before* it, so appending
later turns never changes how an earlier result was trimmed. The client's history and the
pinned-mode ledger are never modified.
"""

from __future__ import annotations

import json
import math
from typing import Any

from quiver.reducer import _allot
from quiver.text import tokenize

MARKER = "quiver: tool result trimmed"
_MARKER_ALLOWANCE = 140  # characters kept aside for omission markers while selecting segments
MAX_JSON_DEPTH = 24  # deeper values are replaced by a marker rather than recursed into


# ---------------------------------------------------------------- scoring

def _scores(units: list[str], query_tokens: set[str]) -> list[float]:
    """IDF-weighted query-token overlap for each unit: rare matching terms score higher."""
    if not units:
        return []
    if not query_tokens:
        return [0.0] * len(units)
    token_sets = [set(tokenize(u)) for u in units]
    n = len(units)
    df: dict[str, int] = {}
    for toks in token_sets:
        for t in query_tokens & toks:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in df}
    return [sum(idf[t] for t in query_tokens & toks) for toks in token_sets]


def _allot_weighted(sizes: list[int], weights: list[float], budget: int) -> list[int]:
    """Share ``budget`` across entries: small ones get what they need, the rest share what
    is left in proportion to their weights. Never sums to more than ``budget``."""
    out = [0] * len(sizes)
    active = list(range(len(sizes)))
    remaining = budget
    while active and remaining > 0:
        ws = [max(weights[i], 0.0) for i in active]
        total_w = sum(ws)
        if total_w <= 0:
            ws = [1.0] * len(active)
            total_w = float(len(active))
        progressed = False
        for idx, i in enumerate(active):
            if sizes[i] <= remaining * ws[idx] / total_w:
                out[i] = sizes[i]
                remaining -= sizes[i]
                active.remove(i)
                progressed = True
                break
        if not progressed:
            for idx, i in enumerate(active):
                out[i] = int(remaining * ws[idx] / total_w)
            break
    return out


def _compact(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, default=str)


# ---------------------------------------------------------------- markers

def _fit_marker(total: int, budget: int) -> str:
    """A compact final marker that fits ``budget`` (used when nothing else can)."""
    omitted = max(0, total - max(0, budget))
    text = f"[{MARKER}; {omitted:,} of {total:,} chars omitted]"
    if len(text) <= budget:
        return text
    return text[: max(0, budget)]


def _gap_marker(count: int, omitted_chars: int, unit: str, total: int, budget: int) -> str:
    if unit == "lines":
        return (f"[{MARKER}; {count} lines ({omitted_chars:,} chars) omitted; "
                f"{total:,} chars original, budget {budget:,}]")
    return (f"[{MARKER}; {omitted_chars:,} chars omitted; "
            f"{total:,} chars original, budget {budget:,}]")


def _root_marker(omitted: int, total: int, budget: int) -> str:
    return (f"[{MARKER}; {omitted:,} of {total:,} chars omitted; kept query-relevant structure, "
            f"head and tail; budget {budget:,}]")


# ---------------------------------------------------------------- text trimming

def _chunk_text(text: str, size: int) -> list[str]:
    """Split ``text`` into chunks of about ``size`` characters at whitespace when possible.
    The chunks partition the text exactly."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        end = min(n, i + size)
        if end < n:
            j = end
            floor = i + max(1, size // 2)
            while j > floor and not text[j - 1].isspace():
                j -= 1
            if j > floor:
                end = j
        out.append(text[i:end])
        i = end
    return out


def _trim_segments(text: str, segments: list[str], query_tokens: set[str], budget: int, unit: str) -> str:
    total = len(text)
    n = len(segments)
    scores = _scores(segments, query_tokens)
    lens = [len(s) for s in segments]
    prefix = [0] * (n + 1)
    for k, length in enumerate(lens):
        prefix[k + 1] = prefix[k] + length
    content_est = max(40, budget - _MARKER_ALLOWANCE)

    selected: set[int] = set()
    used = 0
    head_cap = max(1, content_est // 4)
    head_sel: list[int] = []
    for i in range(n):
        if used + lens[i] > head_cap and head_sel:
            break
        if used + lens[i] > content_est:
            break
        selected.add(i)
        head_sel.append(i)
        used += lens[i]
    tail_sel: list[int] = []
    tail_cap = max(1, content_est // 5)
    tail_used = 0
    for i in range(n - 1, -1, -1):
        if i in selected:
            break
        if tail_used + lens[i] > tail_cap and tail_sel:
            break
        if used + tail_used + lens[i] > content_est:
            break
        selected.add(i)
        tail_sel.append(i)
        tail_used += lens[i]
    anchors = set(head_sel) | set(tail_sel)

    middle = [i for i in range(n) if i not in selected]
    middle_set = set(middle)
    cand_scores: dict[int, float] = {i: scores[i] for i in middle if scores[i] > 0}
    if cand_scores:
        for i in list(cand_scores):
            for j in (i - 1, i + 1):
                if j in middle_set and j not in cand_scores:
                    cand_scores[j] = scores[i] * 0.5
        candidates = sorted(cand_scores, key=lambda i: (-cand_scores[i], i))
    else:
        candidates = middle  # nothing matches: keep leading context like the gateway reducer
    remaining = content_est - used - tail_used
    for i in candidates:
        if remaining <= 0:
            break
        cost = lens[i] + 1
        if cost <= remaining:
            selected.add(i)
            remaining -= cost

    def render(sel: set[int]) -> str:
        pieces: list[str] = []
        prev = 0
        for i in sorted(sel):
            if i > prev:
                omitted_chars = prefix[i] - prefix[prev]
                marker = _gap_marker(i - prev, omitted_chars, unit, total, budget)
                lead = "" if (not pieces or pieces[-1].endswith("\n")) else "\n"
                pieces.append(lead + marker + "\n")
            pieces.append(segments[i])
            prev = i + 1
        if prev < n:
            omitted_chars = prefix[n] - prefix[prev]
            marker = _gap_marker(n - prev, omitted_chars, unit, total, budget)
            lead = "" if (not pieces or pieces[-1].endswith("\n")) else "\n"
            pieces.append(lead + marker + "\n")
        return "".join(pieces)

    while True:
        out = render(selected)
        if len(out) <= budget:
            return out
        removable = [i for i in selected if i not in anchors]
        if removable:
            selected.remove(min(removable, key=lambda i: (scores[i], -i)))
            continue
        if len(selected) > 1:
            selected.remove(max(selected))
            continue
        break
    return _fit_marker(total, budget)


def _trim_text(text: str, query_tokens: set[str], budget: int) -> str:
    total = len(text)
    if total <= budget:
        return text
    if budget <= 0:
        return ""
    if "\n" in text:
        lines = text.splitlines(keepends=True)
        if len(lines) > 1 and max(len(line) for line in lines) <= max(400, budget // 2):
            return _trim_segments(text, lines, query_tokens, budget, "lines")
    size = max(80, min(240, budget // 6))
    chunks = _chunk_text(text, size)
    return _trim_segments(text, chunks, query_tokens, budget, "chars")


# ---------------------------------------------------------------- JSON trimming

def _trim_json_string(value: str, query_tokens: set[str], budget: int) -> str:
    if len(json.dumps(value, ensure_ascii=False)) <= budget:
        return value
    inner = max(40, budget - 2)
    for _ in range(4):
        trimmed = _trim_text(value, query_tokens, inner)
        dumped = len(json.dumps(trimmed, ensure_ascii=False))
        if dumped <= budget:
            return trimmed
        inner -= dumped - budget + 8
        if inner < 40:
            break
    marker = _fit_marker(len(value), budget - 2)
    while len(json.dumps(marker, ensure_ascii=False)) > budget and len(marker) > 8:
        marker = marker[: max(1, len(marker) - 8)]
    return marker


def _list_marker(count: int, omitted_chars: int, total_items: int) -> str:
    return f"[{MARKER}; {count} of {total_items} items omitted ({omitted_chars:,} chars)]"


def _trim_list(items: list[Any], query_tokens: set[str], budget: int, depth: int = 0) -> Any:
    if len(_compact(items)) <= budget:
        return items
    n = len(items)
    if n == 0:
        return items
    if n == 1:
        inner = _trim_node(items[0], query_tokens, max(40, budget - 4), depth)
        return [inner]
    raw = [_compact(x) for x in items]
    lens = [len(s) for s in raw]
    scores = _scores(raw, query_tokens)
    selected: set[int] = {0, n - 1}
    anchors = {0, n - 1}
    content_est = max(60, budget - _MARKER_ALLOWANCE)
    context_cost = max(60, content_est // 5)
    used = min(lens[0], context_cost) + min(lens[n - 1], context_cost) + 4
    middle = list(range(1, n - 1))
    if any(scores[i] > 0 for i in middle):
        candidates = sorted((i for i in middle if scores[i] > 0), key=lambda i: (-scores[i], i))
    else:
        candidates = middle
    item_cap = max(80, content_est // 2)
    for i in candidates:
        cost = min(lens[i], item_cap) + 2
        if used + cost <= content_est:
            selected.add(i)
            used += cost

    prefix = [0] * (n + 1)
    for k, length in enumerate(lens):
        prefix[k + 1] = prefix[k] + length

    def render(sel: set[int]) -> list[Any]:
        idxs = sorted(sel)
        pieces: list[tuple[str, Any]] = []
        prev = 0
        for i in idxs:
            if i > prev:
                pieces.append(("marker", _list_marker(i - prev, prefix[i] - prefix[prev], n)))
            pieces.append(("item", i))
            prev = i + 1
        if prev < n:
            pieces.append(("marker", _list_marker(n - prev, prefix[n] - prefix[prev], n)))
        marker_cost = sum(len(m) + 3 for kind, m in pieces if kind == "marker")
        content_budget = budget - marker_cost - len(pieces) - 3
        if content_budget < 40:
            return [_fit_marker(sum(lens), max(0, budget - 2))]
        weights = [(0.75 if i in anchors else 1.0 + min(scores[i], 4.0) * 0.25) for i in idxs]
        allowances = _allot_weighted([lens[i] for i in idxs], weights, content_budget)
        rendered: dict[int, Any] = {}
        for i, allow in zip(idxs, allowances, strict=True):
            if lens[i] <= allow:
                rendered[i] = items[i]
            else:
                rendered[i] = _trim_node(items[i], query_tokens, max(40, allow), depth)
        return [rendered[val] if kind == "item" else val for kind, val in pieces]

    for _ in range(max(8, n + 4)):
        out = render(selected)
        if len(_compact(out)) <= budget:
            return out
        removable = [i for i in selected if i not in anchors]
        if removable:
            selected.remove(min(removable, key=lambda i: (scores[i], -i)))
            continue
        if len(selected) > 1:
            selected.remove(max(selected))
            continue
        break
    return [_fit_marker(sum(lens), max(0, budget - 2))]


def _trim_dict(obj: dict[str, Any], query_tokens: set[str], budget: int, depth: int = 0) -> Any:
    if len(_compact(obj)) <= budget:
        return obj
    entries = list(obj.items())
    if not entries:
        return obj
    keys = [str(k) for k, _ in entries]
    vals = [v for _, v in entries]
    n = len(entries)
    key_costs = [len(json.dumps(k, ensure_ascii=False)) + 2 for k in keys]
    raw_vals = [_compact(v) for v in vals]
    val_lens = [len(s) for s in raw_vals]
    raw_sizes = [key_costs[i] + val_lens[i] + 1 for i in range(n)]
    scores = _scores([f"{keys[i]} {raw_vals[i]}" for i in range(n)], query_tokens)
    weights = [0.3 + scores[i] + (0.7 if i in (0, n - 1) else 0.0) for i in range(n)]
    active = list(range(n))
    cur_budget = budget
    for _ in range(6):
        avail = cur_budget - 2 - 100  # braces, commas and room for an omitted-fields marker
        if avail < 40:
            break
        allocs = _allot_weighted([raw_sizes[i] for i in active],
                                 [weights[i] for i in active], avail)
        kept: dict[int, int] = {}
        dropped: list[int] = []
        for i, alloc in zip(active, allocs, strict=True):
            allow = alloc - key_costs[i] - 1
            if allow < 40 and alloc < raw_sizes[i]:
                dropped.append(i)
            else:
                kept[i] = max(40, allow)
        if not kept:
            best = max(active, key=lambda i: (weights[i], -i))
            kept = {best: max(40, avail - key_costs[best] - 1)}
            dropped = [i for i in active if i != best]
        out: dict[str, Any] = {}
        for i in sorted(kept):
            allow = kept[i]
            out[entries[i][0]] = (vals[i] if val_lens[i] <= allow
                                  else _trim_node(vals[i], query_tokens, allow, depth))
        if dropped:
            omitted_chars = sum(raw_sizes[i] for i in dropped)
            mkey = "_quiver_omitted"
            while mkey in out or mkey in obj:
                mkey += "_"
            out[mkey] = f"[{MARKER}; {len(dropped)} of {n} fields omitted ({omitted_chars:,} chars)]"
        dumped = _compact(out)
        if len(dumped) <= cur_budget:
            return out
        cur_budget -= (len(dumped) - cur_budget) + 8
    mkey = "_quiver_omitted"
    while mkey in obj:
        mkey += "_"
    return {mkey: _fit_marker(sum(raw_sizes), max(0, budget - len(mkey) - 5))}


def _trim_node(node: Any, query_tokens: set[str], budget: int, depth: int = 0) -> Any:
    budget = max(40, int(budget))
    if depth > MAX_JSON_DEPTH:
        marker = f"[{MARKER}; nested value omitted]"
        return marker[:budget]
    if len(_compact(node)) <= budget:
        return node
    if isinstance(node, str):
        return _trim_json_string(node, query_tokens, budget)
    if isinstance(node, list):
        return _trim_list(node, query_tokens, budget, depth + 1)
    if isinstance(node, dict):
        return _trim_dict(node, query_tokens, budget, depth + 1)
    return node


def _trim_json_root(obj: Any, query_tokens: set[str], budget: int, total_chars: int) -> str | None:
    marker_reserve = len(_root_marker(total_chars, total_chars, budget)) + 40
    content_budget = budget - marker_reserve
    if content_budget < 80:
        return None
    for _ in range(5):
        trimmed = _trim_node(obj, query_tokens, content_budget)
        if not isinstance(trimmed, (dict, list)):
            return None
        base = _compact(trimmed)
        omitted = max(0, total_chars - len(base))
        marker = _root_marker(omitted, total_chars, budget)
        if isinstance(trimmed, dict):
            key = "_quiver_trimmed"
            while key in trimmed:
                key += "_"
            out = _compact({**trimmed, key: marker})
        else:
            out = _compact([*trimmed, marker])
        if len(out) <= budget:
            return out
        content_budget -= (len(out) - budget) + 16
        if content_budget < 80:
            return None
    return None


# ---------------------------------------------------------------- public API

def trim_tool_result(text: str, query: str, budget_chars: int) -> str:
    """``text`` unchanged when it fits ``budget_chars``; otherwise a deterministic,
    query-aware trim of at most ``budget_chars`` characters with an omission marker."""
    if budget_chars <= 0 or len(text) <= budget_chars:
        return text
    query_tokens = set(tokenize(query or ""))
    stripped = text.strip()
    if stripped[:1] in "[{":
        try:
            parsed = json.loads(stripped)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            try:
                out = _trim_json_root(parsed, query_tokens, budget_chars, len(text))
            except RecursionError:
                out = None
            if out is not None and len(out) <= budget_chars:
                return out
    return _trim_text(text, query_tokens, budget_chars)


def _text_parts(content: Any) -> list[str]:
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [p["text"] for p in content
                if isinstance(p, dict) and p.get("type") in ("text", "input_text") and isinstance(p.get("text"), str)]
    return []


def _trim_text_blocks(parts: list[dict[str, Any]], query: str, budget_chars: int,
                      stats: dict[str, Any] | None) -> tuple[list[dict[str, Any]], bool]:
    """Trim the text blocks of a content-part list, sharing the budget between them."""
    text_idx = [i for i, p in enumerate(parts)
                if isinstance(p, dict) and p.get("type") in ("text", "input_text")
                and isinstance(p.get("text"), str)]
    if not text_idx:
        return parts, False
    allowances = _allot([len(parts[i]["text"]) for i in text_idx], budget_chars)
    out = list(parts)
    changed = False
    for i, allow in zip(text_idx, allowances, strict=True):
        old = parts[i]["text"]
        if len(old) > allow:
            new = trim_tool_result(old, query, allow) if allow > 0 else _fit_marker(len(old), 0)
            if new != old:
                out[i] = {**parts[i], "text": new}
                changed = True
                if stats is not None:
                    stats["tool_results_trimmed"] = stats.get("tool_results_trimmed", 0) + 1
                    stats["tool_result_chars_saved"] = stats.get("tool_result_chars_saved", 0) + len(old) - len(new)
    return out, changed


def _trim_result_content(content: Any, query: str, budget_chars: int,
                         stats: dict[str, Any] | None) -> tuple[Any, bool]:
    if isinstance(content, str):
        new = trim_tool_result(content, query, budget_chars)
        if new != content:
            if stats is not None:
                stats["tool_results_trimmed"] = stats.get("tool_results_trimmed", 0) + 1
                stats["tool_result_chars_saved"] = stats.get("tool_result_chars_saved", 0) + len(content) - len(new)
            return new, True
        return content, False
    if isinstance(content, list):
        return _trim_text_blocks(content, query, budget_chars, stats)
    return content, False


def _trim_anthropic(messages: list[dict[str, Any]], budget_chars: int,
                    stats: dict[str, Any] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    query = ""
    changed_any = False
    for msg in messages:
        if msg.get("role") != "user":
            out.append(msg)
            continue
        content = msg.get("content")
        prior = query
        texts = _text_parts(content)
        if any(t.strip() for t in texts):
            query = "\n".join(t for t in texts if t.strip())
        if not isinstance(content, list):
            out.append(msg)
            continue
        result_query = prior or query
        new_content = list(content)
        changed = False
        for i, block in enumerate(content):
            if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                continue
            trimmed, did = _trim_result_content(block.get("content"), result_query, budget_chars, stats)
            if did:
                new_content[i] = {**block, "content": trimmed}
                changed = True
        if changed:
            out.append({**msg, "content": new_content})
            changed_any = True
        else:
            out.append(msg)
    return out if changed_any else messages


def _trim_openai(messages: list[dict[str, Any]], budget_chars: int,
                 stats: dict[str, Any] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    query = ""
    changed_any = False
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            texts = _text_parts(content)
            if any(t.strip() for t in texts):
                query = "\n".join(t for t in texts if t.strip())
            out.append(msg)
            continue
        if role != "tool":
            out.append(msg)
            continue
        trimmed, did = _trim_result_content(content, query, budget_chars, stats)
        if did:
            out.append({**msg, "content": trimmed})
            changed_any = True
        else:
            out.append(msg)
    return out if changed_any else messages


def trim_messages(messages: list[dict[str, Any]], shape: str, budget_chars: int,
                  stats: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Trim oversized tool results in a conversation for one wire format ("anthropic" or
    "openai"). Returns a new list when anything changed and leaves the input untouched.
    Each result is trimmed relative to the latest user text before it, so later turns do not
    change earlier bytes. ``stats`` (optional) accumulates counts and characters saved."""
    if budget_chars <= 0 or not messages:
        return messages
    if shape == "anthropic":
        return _trim_anthropic(messages, budget_chars, stats)
    if shape == "openai":
        return _trim_openai(messages, budget_chars, stats)
    raise ValueError(f"unknown wire shape {shape!r}")
