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
from quiver.signals import AppVocabulary, affordance, extract_entities, producers_for, required_ids, supplied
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
        self.use_signals = True
        self._vocab: AppVocabulary | None = None
        self._vocab_key: tuple | None = None
        self.catalog = catalog
        self.retriever = retriever
        self.usage = usage

    def vocab(self) -> AppVocabulary:
        key = (id(self.catalog), len(self.catalog))
        if self._vocab is None or self._vocab_key != key:
            self._vocab = AppVocabulary(self.catalog)
            self._vocab_key = key
        return self._vocab

    def _producers(self, rec, param: str, task: str):
        from quiver.signals import names_something

        key = (rec.qualified, param, names_something(task), id(self.catalog), len(self.catalog))
        cache = self.__dict__.setdefault("_prod_cache", {})
        if key not in cache:
            if len(cache) > 5000:
                cache.clear()
            cache[key] = producers_for(rec, param, self.catalog, task)
        return cache[key]

    def _entity_apps(self, entities: dict) -> dict[str, int]:
        out: dict[str, int] = {}
        for kind in entities:
            if kind in ("time", "path", "url"):  # too many apps take these
                continue
            servers = {r.server for r in self.catalog if affordance(r, {kind: [1]})}
            if len(servers) == 1:
                s = next(iter(servers))
                out[s] = out.get(s, 0) + 1
        return out

    def _search(self, text: str, task_affinity: dict[str, int], entities: dict) -> list[tuple[str, float]]:
        base = self.retriever.search(text, 30)
        if not self.use_signals or not base:
            return base[:15]
        aff = self.vocab().affinity(text) or {}
        if not aff and entities:
            # A literal that only one app takes ("#design" -> a Slack channel, "PAY-12" ->
            # a Jira key) names that app as clearly as saying it.
            aff = self._entity_apps(entities)
        paths: list[tuple[float, list[str]]] = [(1.0, [k for k, _ in base])]
        if aff:
            # The request names an app: that app's tools first, in retrieval order, then the rest.
            pref = [k for k, _ in base if (r := self.catalog.get(k)) and r.server in aff]
            # Tools of the named app that retrieval missed entirely still get a chance.
            seen = set(pref)
            extra = [q for q, _ in self.retriever.bm25.search(text, 60) if q not in seen
                     and (r := self.catalog.get(q)) and r.server in aff]
            paths.append((1.0, pref + extra[:5]))
        elif task_affinity:
            pref = [k for k, _ in base if (r := self.catalog.get(k)) and r.server in task_affinity]
            weak = any(v < 0 for v in task_affinity.values())
            paths.append((0.25 if weak else 0.5, pref))
        if entities:
            fit = [k for k, _ in base if (r := self.catalog.get(k)) and affordance(r, entities)]
            if fit:
                paths.append((0.5, fit))
        k_rrf = 20
        fused: dict[str, float] = {}
        for w, ranking in paths:
            for rank, key in enumerate(ranking, 1):
                fused[key] = fused.get(key, 0.0) + w / (k_rrf + rank)
        return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:15]

    def plan(self, task: str, max_tools: int = 8, exclude: set[str] | None = None) -> list[Pick]:
        exclude = exclude or set()
        intents = decompose(task)
        entities = extract_entities(task) if self.use_signals else {}
        task_aff = self.vocab().affinity(task) if self.use_signals else {}
        # A step that names no app inherits the task's apps only when no other step names
        # one: in "find TODOs in the code and file a GitHub issue", GitHub belongs to step 2.
        own = [self.vocab().affinity(i) if self.use_signals else {} for i in intents]
        claimed = set().union(*own) if own else set()
        per_intent: list[list[tuple[str, float]]] = []
        for intent, mine in zip(intents, own, strict=True):
            # (Inherited at a lower weight, since the app may belong to another step.)
            inherit = {} if (not mine and claimed and len(intents) > 1) else task_aff
            ents = extract_entities(intent) if self.use_signals else {}
            per_intent.append([(k, s) for k, s in self._search(intent, inherit, ents) if k not in exclude])
        whole = [(k, s) for k, s in self._search(task, task_aff, entities) if k not in exclude]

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
                close(tool)

        def close(tool: str) -> None:
            # Prerequisite closure, applied the moment a tool joins: a tool that needs an ID
            # the request doesn't give brings the reader that produces it, right after it.
            if not self.use_signals:
                return
            rec = self.catalog.get(tool)
            if not rec:
                return
            for param in required_ids(rec):
                if supplied(param, entities, task):
                    continue
                for prod in self._producers(rec, param, task):
                    if len(picks) < max_tools and prod.qualified not in exclude and prod.qualified not in picks:
                        add(prod.qualified, picks[tool].score * 0.98, f"provides {param} for {tool}")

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

        fill(range(1))

        fill(range(1, 2))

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
