"""The usage lane: learn from past requests that led to tools, without hurting new requests.

Every request that ended in tool calls is a free, labelled example: "this wording needed these
tools". Mixing those requests into the tools' own text helps a lot when the same tools come up
again and hurts when a request needs a tool nobody has used yet (the logged wording crowds it
out). So the lane keeps them in a channel of their own:

1. **Index.** One small BM25 index whose documents are past requests, each labelled with the
   *set* of tools it led to (so tools used together come along together).
2. **Resemblance.** A new request is scored against it. A score is divided by the request's
   score against an exact copy of itself, so 1.0 means "worded like a past request" and
   ~0 means "nothing like anything logged". Words never seen in the log lower it.
3. **Evidence.** Each tool gets one number from the neighbours that used it (the best
   resemblance, or a noisy-or over them).
4. **Calibration, from the log only.** Leave-one-out over the log: each past request is
   scored against all the others, and isotonic regression learns how often a tool with
   evidence x really was needed. Nothing is hand-set; a log where requests rarely repeat
   learns low probabilities by itself.
5. **Fusion.** The main ranking's rank r is worth its precision at rank r, measured on the
   same log (``main_precision``). Every candidate gets 1 - (1 - q_rank)(1 - p_lane) and the
   list is re-sorted. With no resembling past request p_lane is 0 for every tool, the
   scores are the non-increasing q_rank, ties keep main's order, and the ranking is
   exactly main's.

Pure Python, no extra dependencies; fitting 1k logged requests takes well under a second.
"""

from __future__ import annotations

import bisect
import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence

from quiver.text import tokenize

LogEntry = tuple[str, frozenset[str]]


class RequestIndex:
    """BM25 over past requests (k1=1.2, b=0.75), with a self-normalised similarity."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tf: list[Counter] = []
        self._len: list[int] = []
        self._df: Counter = Counter()
        self._post: dict[str, list[int]] = {}
        self._avgdl = 1.0

    def build(self, texts: Sequence[str]) -> None:
        self._tf, self._len, self._df, self._post = [], [], Counter(), {}
        for i, text in enumerate(texts):
            toks = tokenize(text)
            tf = Counter(toks)
            self._tf.append(tf)
            self._len.append(len(toks))
            self._df.update(tf.keys())
            for t in tf:
                self._post.setdefault(t, []).append(i)
        self._avgdl = (sum(self._len) / len(self._len)) if self._len and sum(self._len) else 1.0

    def __len__(self) -> int:
        return len(self._tf)

    def _idf(self, term: str) -> float:
        n, df = len(self._tf), self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _term(self, tf: int, dl: int) -> float:
        return tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl))

    def similar(self, query: str, limit: int = 10, skip: int | None = None) -> list[tuple[int, float]]:
        """Past requests resembling ``query``: (index, similarity in [0, 1]), best first.
        ``skip`` leaves one document out (leave-one-out calibration)."""
        toks = tokenize(query)
        if not toks or not self._tf:
            return []
        qtf = Counter(toks)
        self_score = sum(self._idf(t) * self._term(c, len(toks)) for t, c in qtf.items())
        if self_score <= 0:
            return []
        scores: dict[int, float] = {}
        for t in qtf:
            idf = self._idf(t)
            for d in self._post.get(t, ()):
                if d == skip:
                    continue
                scores[d] = scores.get(d, 0.0) + idf * self._term(self._tf[d][t], self._len[d])
        best = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]
        return [(d, min(1.0, s / self_score)) for d, s in best]


class Isotonic:
    """Monotone (non-decreasing) calibration by pool-adjacent-violators, each block smoothed
    with ``prior`` pseudo-counts toward the overall rate."""

    def __init__(self, prior: float = 2.0) -> None:
        self.prior = prior
        self._uppers: list[float] = []
        self._values: list[float] = []
        self.base_rate = 0.0

    def fit(self, xs: Sequence[float], ys: Sequence[int]) -> Isotonic:
        if not xs:
            self._uppers, self._values = [], []
            return self
        self.base_rate = sum(ys) / len(ys)
        grouped: dict[float, list[int]] = {}
        for x, y in zip(xs, ys, strict=True):
            g = grouped.setdefault(round(x, 6), [0, 0])
            g[0] += y
            g[1] += 1
        blocks: list[list[float]] = []  # [upper x, positives, count]
        for x in sorted(grouped):
            pos, n = grouped[x]
            blocks.append([x, pos, n])
            while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]:
                ux, p2, n2 = blocks.pop()
                blocks[-1][0] = ux
                blocks[-1][1] += p2
                blocks[-1][2] += n2
        a, r = self.prior, self.base_rate
        self._uppers = [b[0] for b in blocks]
        vals = [(b[1] + a * r) / (b[2] + a) for b in blocks]
        for i in range(1, len(vals)):  # smoothing can break monotonicity slightly; restore it
            vals[i] = max(vals[i], vals[i - 1])
        self._values = vals
        return self

    def __call__(self, x: float) -> float:
        if not self._values:
            return 0.0
        i = bisect.bisect_left(self._uppers, round(x, 6))
        return self._values[min(i, len(self._values) - 1)]


class UsageLane:
    """Past requests as a separate, calibrated retrieval channel (see the module docstring)."""

    def __init__(self, neighbours: int = 20, feature: str = "max", prior: float = 2.0, min_logs: int = 20,
                 fusion: str = "prp") -> None:
        if feature not in ("max", "noisy-or", "vote"):
            raise ValueError(f"unknown feature {feature!r}")
        if fusion != "prp" and not (fusion.startswith("slots-") and fusion[6:].isdigit()):
            raise ValueError(f"unknown fusion {fusion!r}")
        self.fusion = fusion
        self.neighbours = neighbours
        self.feature = feature
        self.prior = prior
        self.min_logs = min_logs
        self.logs: list[LogEntry] = []
        self.index = RequestIndex()
        self.calibration = Isotonic(prior)
        self._main_q: dict[int, list[float]] = {}

    @property
    def active(self) -> bool:
        return len(self.logs) >= self.min_logs

    # ---------- fitting ----------
    def fit(self, logs: Iterable[tuple[str, Iterable[str]]]) -> UsageLane:
        self.logs = [(q, frozenset(ts)) for q, ts in logs if q and ts]
        self.index.build([q for q, _ in self.logs])
        self._main_q = {}
        xs: list[float] = []
        ys: list[int] = []
        if self.active:
            for i, (q, need) in enumerate(self.logs):
                for tool, x in self._features(q, skip=i).items():
                    xs.append(x)
                    ys.append(int(tool in need))
        self.calibration = Isotonic(self.prior).fit(xs, ys)
        return self

    def _features(self, query: str, skip: int | None = None) -> dict[str, float]:
        out: dict[str, float] = {}
        total = 0.0
        for d, sim in self.index.similar(query, self.neighbours, skip=skip):
            if sim <= 0:
                continue
            total += sim
            for tool in self.logs[d][1]:
                if self.feature == "max":
                    out[tool] = max(out.get(tool, 0.0), sim)
                elif self.feature == "vote":  # TIFU-KNN-style similarity-weighted vote
                    out[tool] = out.get(tool, 0.0) + sim
                else:
                    out[tool] = 1.0 - (1.0 - out.get(tool, 0.0)) * (1.0 - sim)
        if self.feature == "vote" and total > 0:
            out = {t: v / total for t, v in out.items()}
        return out

    def evidence(self, query: str) -> dict[str, float]:
        """Calibrated probability that each tool is needed, from resembling past requests."""
        if not self.active:
            return {}
        return {t: p for t, x in self._features(query).items() if (p := self.calibration(x)) > 0}

    # ---------- the main ranking's side of the fusion ----------
    def has_main_precision(self, budget: int) -> bool:
        return budget in self._main_q

    def set_main_precision(self, budget: int, rankings: Sequence[Sequence[str]],
                           needs: Sequence[Iterable[str]]) -> list[float]:
        """How often main's rank-r pick was needed, on logged requests (same budget)."""
        hits = [0] * budget
        n = 0
        for ranked, need in zip(rankings, needs, strict=True):
            need = set(need)
            if not need:
                continue
            n += 1
            for r, tool in enumerate(list(ranked)[:budget]):
                hits[r] += tool in need
        q = [h / n if n else 0.0 for h in hits]
        for i in range(1, len(q)):  # a lower rank is never worth more than a higher one
            q[i] = min(q[i], q[i - 1])
        self._main_q[budget] = q
        return q

    def fit_main_precision(self, budget: int, ranker: Callable[[str, int], list[str]],
                           allowed: Callable[[str], bool] | None = None, sample: int = 400) -> list[float]:
        """Measure main's precision by running ``ranker`` on (up to ``sample``) logged requests
        whose tools all exist now (``allowed``)."""
        pool = [(q, need) for q, need in self.logs if allowed is None or all(allowed(t) for t in need)]
        pool = pool[-sample:]
        return self.set_main_precision(budget, [ranker(q, budget) for q, _ in pool], [n for _, n in pool])

    def main_precision(self, budget: int) -> list[float]:
        return self._main_q.get(budget, [])

    # ---------- fusion ----------
    def fuse(self, main: Sequence[str], lane: dict[str, float], budget: int,
             allowed: Callable[[str], bool] | None = None) -> list[tuple[str, float, float]]:
        """Merge main's ranking with lane evidence: (tool, fused probability, lane p), best
        first, at most ``budget``. Returns main's order untouched when nothing in ``lane``
        is worth more than main's own pick at that rank."""
        if self.fusion.startswith("slots-") and lane:
            # Repeat/explore with reserved slots: memory's best take the first s places.
            s = int(self.fusion[6:])
            mem = [t for t, _ in sorted(lane.items(), key=lambda x: (-x[1], x[0]))
                   if allowed is None or allowed(t) or t in main][:s]
            rest = [t for t in main if t not in mem]
            return [(t, lane.get(t, 0.0), lane.get(t, 0.0)) for t in (mem + rest)[:budget]]
        q = self._main_q.get(budget) or []
        if not q or not lane:  # nothing to weigh the lane against, or nothing from it
            return [(t, 0.0, 0.0) for t in list(main)[:budget]]
        rank = {t: r for r, t in enumerate(main)}
        cands = list(main) + [t for t in lane if t not in rank and (allowed is None or allowed(t))]

        def q_at(r: int) -> float:
            return q[min(r, len(q) - 1)]

        scored = []
        for t in cands:
            r = rank.get(t)
            qm = q_at(r) if r is not None else 0.0
            p = lane.get(t, 0.0)
            scored.append((1.0 - (1.0 - qm) * (1.0 - p), r if r is not None else len(main), -p, t))
        scored.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
        return [(t, f, -negp) for f, _r, negp, t in scored[:budget]]
