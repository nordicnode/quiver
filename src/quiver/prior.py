"""What to show when the request gives no evidence.

Lexical retrieval scores a tool by the request words it shares. When the catalog uses none of
the request's words ("what do you remember about Sam" against a knowledge-graph server whose
tools say "entities" and "observations"), every score is zero and a planner built only on
retrieval returns nothing, which leaves the agent with no tools at all.

Two pieces fix that in a general way:

* :func:`evidence_share` measures how much of the request the catalog's vocabulary explains:
  the IDF mass of the request's content words that occur in the index, over the IDF mass of all
  of them (a word no tool uses gets the largest possible IDF). It is the same for any catalog
  and any wording, and it is what the fallback floor is calibrated on.

* :class:`PriorChannel` ranks tools without word-level evidence. It backs off from words to
  spelling (character 3-grams of the request against each tool's name, server and description,
  TF-IDF weighted, so "remember" still leans to "memory" and a typo still finds its tool), then
  to the user's own usage counts, then to read-only tools (with no evidence of intent, the safe
  tools that show what exists), and it spreads the picks over servers so a loadout chosen without
  evidence shows each server instead of one.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from quiver.catalog import Catalog, ToolRecord
from quiver.text import split_identifier, tokenize

FALLBACK_REASON = "no word of the request is used by any tool"


def evidence_share(bm25, query: str) -> float:
    """Share of the request's information (IDF mass of its content words) that occurs in the
    index. 1.0 for a request with no content words at all would be wrong (nothing to explain is
    not evidence), so that case is 0.0."""
    terms = tokenize(query)
    if not terms or not getattr(bm25, "_docs", None):
        return 0.0
    n = len(bm25._docs)
    top = math.log(1 + (n + 0.5) / 0.5)  # the IDF of a word no tool uses
    known = total = 0.0
    for t in terms:
        if bm25._df.get(t, 0):
            w = bm25._idf(t)
            known += w
            total += w
        else:
            total += top
    return known / total if total else 0.0


def _grams(text: str, n: int = 3) -> Counter:
    out: Counter = Counter()
    for w in tokenize(text, drop_stopwords=True):
        w = f"<{w}>"
        for i in range(len(w) - n + 1):
            out[w[i:i + n]] += 1
    return out


def _tool_text(rec: ToolRecord) -> str:
    return f"{split_identifier(rec.server)} {split_identifier(rec.name)} {rec.title or ''} {rec.description or ''}"


class PriorChannel:
    """Ranking without word-level evidence (see the module docstring)."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        self.version = catalog.version
        self._vec: dict[str, dict[str, float]] = {}
        df: Counter = Counter()
        grams = {}
        for r in catalog:
            g = _grams(_tool_text(r))
            grams[r.qualified] = g
            df.update(g.keys())
        n = max(1, len(grams))
        self._idf = {g: math.log(1 + n / d) for g, d in df.items()}
        for q, g in grams.items():
            v = {k: (1 + math.log(c)) * self._idf[k] for k, c in g.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self._vec[q] = {k: x / norm for k, x in v.items()}

    def spelling(self, query: str) -> dict[str, float]:
        g = _grams(query)
        v = {k: (1 + math.log(c)) * self._idf[k] for k, c in g.items() if k in self._idf}
        if not v:
            return {}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out = {}
        for q, dv in self._vec.items():
            s = sum(x * dv.get(k, 0.0) for k, x in v.items()) / norm
            if s > 0:
                out[q] = s
        return out

    def rank(self, query: str, k: int, usage: dict[str, int] | None = None,
             exclude: set[str] | None = None) -> list[tuple[str, float, str]]:
        """Up to ``k`` tools as (name, score, reason), spread over servers."""
        exclude = exclude or set()
        usage = usage or {}
        spell = self.spelling(query)

        def key(r: ToolRecord):
            return (-spell.get(r.qualified, 0.0), -usage.get(r.qualified, 0),
                    0 if r.read_only is True or (r.read_only is None and _reads(r)) else 1, r.qualified)

        by_server: dict[str, list[ToolRecord]] = defaultdict(list)
        for r in sorted((r for r in self.catalog if r.qualified not in exclude), key=key):
            by_server[r.server].append(r)
        # Servers in the order of their best tool.
        servers = sorted(by_server, key=lambda s: key(by_server[s][0]))
        out: list[tuple[str, float, str]] = []
        depth = 0
        while len(out) < k and any(len(v) > depth for v in by_server.values()):
            for s in servers:
                if depth < len(by_server[s]) and len(out) < k:
                    r = by_server[s][depth]
                    sp = spell.get(r.qualified, 0.0)
                    if sp > 0:
                        why = f"{FALLBACK_REASON}; closest by spelling ({sp:.2f})"
                    elif usage.get(r.qualified):
                        why = f"{FALLBACK_REASON}; one of your most used tools"
                    else:
                        why = f"{FALLBACK_REASON}; shown so each server is represented"
                    out.append((r.qualified, sp, why))
            depth += 1
        return out


def _reads(rec: ToolRecord) -> bool:
    from quiver.signals import names_a_read

    return names_a_read(rec)
