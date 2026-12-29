"""Substitutes vs complements: which near-duplicates should compete for one slot.

Ranking tools one by one gives a near-duplicate of a picked tool (another "read" variant, the
same action on another server) its full score, so it takes a slot that a tool for another part
of the request would have used. Whether two similar tools are *alternatives* (substitutes) or
*needed together* (complements: ``get_team`` and ``get_team_races``) is not something to guess,
so it is learned from public multi-tool requests: ``scripts/train_substitutes.py`` measures, for
pairs of retrieved candidates where one is needed, how the chance that the other is needed too
(co-need) depends on how similar the two tools are. The result ships as a small table
(``quiver/data/coneed.json``).

At selection time ``discount(a, b)`` = min(1, P(co-need | sim(a, b)) / base rate): the lift of
co-need, never above 1, so complements are never pushed down, and a pair whose similarity makes
co-need *less* likely than for a random candidate pair is treated as rivals in proportion.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from quiver.catalog import Catalog, ToolRecord
from quiver.text import split_identifier, tokenize

DATA = Path(__file__).parent / "data" / "coneed.json"


def _fields(rec: ToolRecord) -> Counter:
    c: Counter = Counter()
    for t in tokenize(split_identifier(f"{rec.title or ''} {rec.name}")):
        c["n:" + t] += 1
    for t in tokenize(rec.description or ""):
        c["d:" + t] += 1
    return c


class TextVectors:
    """TF-IDF vectors of tool names and descriptions (name and description words kept apart)."""

    def __init__(self, records: list[ToolRecord]) -> None:
        raw = {r.qualified: _fields(r) for r in records}
        df: Counter = Counter()
        for c in raw.values():
            df.update(c.keys())
        n = max(1, len(raw))
        self.vec: dict[str, dict[str, float]] = {}
        for k, c in raw.items():
            v = {t: (1 + math.log(f)) * math.log(1 + n / df[t]) for t, f in c.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.vec[k] = {t: x / norm for t, x in v.items()}

    def cosine(self, a: str, b: str) -> float:
        va, vb = self.vec.get(a), self.vec.get(b)
        if not va or not vb:
            return 0.0
        if len(vb) < len(va):
            va, vb = vb, va
        return sum(x * vb.get(t, 0.0) for t, x in va.items())


def _pav(rates: list[float], weights: list[float], increasing: bool) -> list[float]:
    vals = rates if increasing else [-r for r in rates]
    blocks: list[list[float]] = []  # [value, weight, count]
    for v, w in zip(vals, weights, strict=True):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    out: list[float] = []
    for v, _w, c in blocks:
        out.extend([v] * c)
    return out if increasing else [-x for x in out]


def isotonic(pairs: list[tuple[float, int]], base: float, bins: int = 20, prior: float = 2.0) -> dict:
    """Quantile bins of similarity, smoothed rates (``prior`` pseudo-counts toward ``base``), then
    a monotone fit in whichever direction fits the bins better (weighted squared error)."""
    pairs = sorted(pairs)
    size = max(1, len(pairs) // bins)
    edges, rates, ns = [], [], []
    for i in range(0, len(pairs), size):
        chunk = pairs[i:i + size]
        if len(chunk) < size // 2 and rates:  # fold a short tail into the last bin
            k = ns[-1]
            rates[-1] = (rates[-1] * (k + prior) + sum(y for _, y in chunk)) / (k + len(chunk) + prior)
            ns[-1] += len(chunk)
            continue
        edges.append(chunk[0][0])
        ns.append(len(chunk))
        rates.append((sum(y for _, y in chunk) + prior * base) / (len(chunk) + prior))
    fits = {inc: _pav(rates, [float(n) for n in ns], inc) for inc in (True, False)}
    err = {inc: sum(n * (r - f) ** 2 for r, f, n in zip(rates, fit, ns, strict=True)) for inc, fit in fits.items()}
    inc = min(err, key=err.get)
    return {"edges": edges, "q": fits[inc], "raw": rates, "n": ns, "increasing": inc}


class Substitutes:
    def __init__(self, catalog: Catalog, table: dict | None = None) -> None:
        self.version = catalog.version
        self.vectors = TextVectors(list(catalog))
        t = table or json.loads(DATA.read_text())
        self.base = float(t["base"])
        self.edges = [float(x) for x in t["edges"]]
        self.q = [float(x) for x in t["q"]]
        self._cache: dict[tuple[str, str], float] = {}

    def coneed(self, sim: float) -> float:
        i = 0
        for j, e in enumerate(self.edges):
            if sim >= e:
                i = j
        return self.q[i]

    def discount(self, a: str, b: str) -> float:
        key = (a, b) if a <= b else (b, a)
        d = self._cache.get(key)
        if d is None:
            d = min(1.0, self.coneed(self.vectors.cosine(a, b)) / self.base) if self.base > 0 else 1.0
            if len(self._cache) > 200_000:
                self._cache.clear()
            self._cache[key] = d
        return d

    def reorder(self, ranked: list[tuple[str, float]], picked: list[str]) -> list[tuple[str, float]]:
        """Greedy: each next tool maximises score x product of its discounts against everything
        already picked (the loadout so far, then this list's own earlier choices)."""
        chosen: list[str] = list(picked)
        rest = list(ranked)
        out: list[tuple[str, float]] = []
        mult = {k: 1.0 for k, _ in rest}
        for k, _ in rest:
            for p in picked:
                if p != k:
                    mult[k] *= self.discount(p, k)
        while rest:
            j = max(range(len(rest)), key=lambda i: (rest[i][1] * mult[rest[i][0]], -i))
            k, s = rest.pop(j)
            out.append((k, s))
            if k not in chosen:
                chosen.append(k)
                for k2, _ in rest:
                    mult[k2] *= self.discount(k, k2)
        return out
