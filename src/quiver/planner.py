"""Whole-task loadout planning.

Plain tool search answers "which tool does the next step need?". Agents fail when a tool
they need three steps later never surfaces. The planner instead:

1. splits the task into sub-intents ("find the failing test, fix it, then open a PR" ->
   three intents) and retrieves for each one, plus the task as a whole;
2. guarantees coverage: the best tool of every intent gets a slot before any intent gets
   a second one;
3. adds tools this user has learned to reach for on similar requests;
4. expands with companions and likely next steps from usage memory, when budget allows.

Every pick carries its reasons, so ``explain=True`` shows why a tool is in the loadout.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from quiver.catalog import Catalog
from quiver.retrieval.hybrid import HybridRetriever
from quiver.text import tokenize
from quiver.usage import UsageStore

_SPLIT = re.compile(
    r"(?:[.;!?\n]+|\bthen\b|\bafter that\b|\bafterwards\b|\bfinally\b|\balso\b|,\s*and\b|\band then\b|,)",
    re.IGNORECASE,
)
_AND = re.compile(r"\band\b", re.IGNORECASE)


@dataclass
class Pick:
    tool: str
    score: float
    reasons: list[str] = field(default_factory=list)


def decompose(task: str, max_intents: int = 6) -> list[str]:
    parts = [p.strip(" ,") for p in _SPLIT.split(task) if p and p.strip(" ,")]
    intents: list[str] = []
    for p in parts:
        # Split "X and Y" only when both halves are substantial.
        halves = [h.strip() for h in _AND.split(p)]
        if len(halves) > 1 and all(len(tokenize(h)) >= 2 for h in halves):
            intents.extend(halves)
        else:
            intents.append(p)
    intents = [i for i in intents if len(tokenize(i)) >= 1]
    seen: set[str] = set()
    out = []
    for i in intents:
        key = " ".join(tokenize(i))
        if key and key not in seen:
            seen.add(key)
            out.append(i)
    return out[:max_intents]


class Planner:
    def __init__(
        self, catalog: Catalog, retriever: HybridRetriever, usage: UsageStore | None = None, floor: float = 0.35
    ) -> None:
        self.floor = floor
        self.catalog = catalog
        self.retriever = retriever
        self.usage = usage

    def plan(self, task: str, max_tools: int = 8, exclude: set[str] | None = None) -> list[Pick]:
        exclude = exclude or set()
        intents = decompose(task)
        per_intent: list[list[tuple[str, float]]] = []
        for intent in intents:
            per_intent.append([(k, s) for k, s in self.retriever.search(intent, 15) if k not in exclude])
        whole = [(k, s) for k, s in self.retriever.search(task, 15) if k not in exclude]

        picks: dict[str, Pick] = {}

        def add(tool: str, score: float, reason: str) -> None:
            if tool in exclude or tool not in self.catalog:
                return
            p = picks.get(tool)
            if p:
                p.score = max(p.score, score)
                if reason not in p.reasons:
                    p.reasons.append(reason)
            else:
                picks[tool] = Pick(tool, score, [reason])

        multi = len(intents) > 1
        lists: list[tuple[str, list[tuple[str, float]]]] = []
        for idx, results in enumerate(per_intent):
            label = f"step {idx + 1}: {intents[idx][:60]}" if multi else "matches the task"
            lists.append((label, results))
        if multi:
            lists.append(("matches the whole task", whole))

        # 1. Learned from this user's history goes first: it is the strongest signal we have.
        if self.usage:
            for k, s in self.usage.learned(task):
                if len(picks) < max_tools:
                    add(k, 1.0 + s, "you used it for a similar request")

        # 2. Coverage, then depth: rank 1 of every list, then rank 2 of every list, ...
        #    A list stops contributing once its scores fall below ``floor`` of its own best.
        def fill(depths: range) -> None:
            for depth in depths:
                progressed = False
                for label, results in lists:
                    if len(picks) >= max_tools:
                        return
                    if len(results) <= depth:
                        continue
                    k, s = results[depth]
                    if depth >= 2 and s < self.floor * results[0][1]:
                        continue
                    progressed = True
                    add(k, s if depth == 0 else s * 0.999, label)
                if not progressed:
                    return

        fill(range(0, 2))

        # 3. Companions and likely next steps, from this user's sessions, before deeper ranks.
        if self.usage and len(picks) < max_tools:
            chosen = list(picks)
            for t, s in self.usage.companions(chosen):
                if s >= 0.5 and len(picks) < max_tools:
                    add(t, 0.0, f"usually used alongside these ({s:.0%} of sessions)")
            for c in chosen[:4]:
                for t, s in self.usage.next_steps(c):
                    if s >= 0.4 and len(picks) < max_tools:
                        add(t, 0.0, f"often comes next after {c}")

        fill(range(2, 15))
        return list(picks.values())[:max_tools]
