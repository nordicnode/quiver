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

import math
import os
import re
from dataclasses import dataclass, field

from quiver.catalog import Catalog
from quiver.retrieval.hybrid import HybridRetriever
from quiver.signals import AppVocabulary, producers_for, required_ids
from quiver.text import tokenize
from quiver.usage import UsageStore
from quiver.usage_lane import UsageLane

_SPLIT = re.compile(
    r"(?:[.;!?]+(?=\s|$)|\n+|\bthen\b|\bafter that\b|\bafterwards\b|\bfinally\b|\balso\b|,\s*and\b|\band then\b|,)",
    re.IGNORECASE,
)
_AND = re.compile(r"\band\b", re.IGNORECASE)


class Literals:
    """Values in a text grounded to parameters (learned, quiver.grounding)."""

    def __init__(self, grounder, text: str, hits: list, n_servers: int) -> None:
        self.g, self.text, self.hits, self.n_servers = grounder, text, hits, n_servers
        self._scores: dict[str, float] | None = None

    def __bool__(self) -> bool:
        return bool(self.hits)

    def scores(self) -> dict[str, float]:
        if self._scores is None:
            best: dict[tuple[str, str], float] = {}
            for span, i, v, how in self.hits:
                if how == "type":  # an integer parameter takes any number: that alone ranks nothing
                    continue
                key = (self.g.params[i].tool, span)
                best[key] = max(best.get(key, 0.0), v)
            out: dict[str, float] = {}
            for (tool, _span), v in best.items():
                out[tool] = out.get(tool, 0.0) + v
            self._scores = out
        return self._scores

    def apps(self) -> dict[str, int]:
        # With one server there is no app to single out.
        return self.g.named_servers(self.text, self.hits) if self.n_servers > 1 else {}

    def fit(self, base: list[str], limit: int = 15) -> list[str]:
        """Tools that take the request's values: strongest grounding first, ties in retrieval
        order; tools retrieval missed can join (a value can name a tool no word does)."""
        sc = self.scores()
        rank = {k: i for i, k in enumerate(base)}
        tools = sorted(sc, key=lambda t: (-sc[t], rank.get(t, len(rank)), t))
        return tools[:limit]

    def supplied(self, tool: str, param: str) -> bool:
        return bool(self.g) and any(self.g.params[i].tool == tool and self.g.params[i].name == param
                                    for _s, i, _v, _h in self.hits)


class RegexLiterals(Literals):
    """The hand patterns (signals.ENTITY_PATTERNS)."""

    def __init__(self, catalog, text: str) -> None:
        from quiver.signals import extract_entities

        self.catalog, self.text = catalog, text
        self.ents = extract_entities(text)
        self.hits = list(self.ents)

    def apps(self) -> dict[str, int]:
        from quiver.signals import affordance

        out: dict[str, int] = {}
        for kind in self.ents:
            if kind in ("time", "path", "url"):
                continue
            servers = {r.server for r in self.catalog if affordance(r, {kind: [1]})}
            if len(servers) == 1:
                s = next(iter(servers))
                out[s] = out.get(s, 0) + 1
        return out

    def fit(self, base: list[str], limit: int = 15) -> list[str]:
        from quiver.signals import affordance

        return [k for k in base if (r := self.catalog.get(k)) and affordance(r, self.ents)]

    def supplied(self, tool: str, param: str) -> bool:
        from quiver.signals import supplied

        return supplied(param, self.ents, self.text)


@dataclass
class Pick:
    tool: str
    score: float
    reasons: list[str] = field(default_factory=list)


_ABBREV = re.compile(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|approx|No)\.", re.IGNORECASE)


def decompose(
    task: str, max_intents: int = 6, actions: set[str] | None = None, retriever=None
) -> list[str]:
    """Split a request into the steps it asks for.

    With ``actions`` (the action words of the catalog, see ``Planner.actions``), a fragment
    that asks for nothing ("checking out on March 25th", "including Ginza") is a detail of
    the step before it, not a step of its own, and is merged back into it. With a
    ``retriever`` too (keyword-only BM25, see evals/PREREG-splitting.md), such a fragment
    stays its own step when its top tool is outside the top 5 of the step it would merge
    into: its retrieval adds evidence that step does not have.
    """
    text = _ABBREV.sub(lambda m: m.group(0)[:-1], task)
    parts = [p.strip(" ,") for p in _SPLIT.split(text) if p and p.strip(" ,")]
    intents: list[str] = []
    for p in parts:
        # Split "X and Y" only when both halves are substantial.
        halves = [h.strip() for h in _AND.split(p)]
        if len(halves) > 1 and all(len(tokenize(h)) >= 2 for h in halves):
            intents.extend(halves)
        else:
            intents.append(p)
    intents = [i for i in intents if len(tokenize(i)) >= 1]
    if actions is not None and intents:
        merged: list[str] = []
        top5: dict[str, set[str]] = {}
        for i in intents:
            if merged and not _has_action(i, actions):
                if retriever is not None and _adds_need(i, merged[-1], retriever, top5):
                    merged.append(i)
                else:
                    merged[-1] = f"{merged[-1]}, {i}"
            else:
                merged.append(i)
        intents = merged
    seen: set[str] = set()
    out = []
    for i in intents:
        key = " ".join(tokenize(i))
        if key and key not in seen:
            seen.add(key)
            out.append(i)
    return out[:max_intents]


COMMON_VERBS = (
    "get make need want help add remove send open close check show find put bring take give keep let "
    "look see tell ask say leave react reply post read write edit change fix move copy clone run start "
    "stop restart kill build deploy ship merge commit push pull tag assign close resolve cancel book "
    "schedule plan create delete drop insert update upload download install sort summarise summarize "
    "compare count list search query explain review approve invite notify remind mark set turn play "
    "pause skip buy order pay transfer convert translate calculate track monitor measure test record "
    "save archive share print rename sign log catch pick choose recommend suggest inquire modify touch"
)


def _has_action(fragment: str, actions: set[str]) -> bool:
    return bool(set(tokenize(fragment)) & actions)


def _keyword_hits(retriever, text: str, limit: int) -> list[str]:
    bm25 = getattr(retriever, "bm25", None)
    search = bm25.search if bm25 is not None else retriever.search
    return [k for k, _ in search(text, limit)]


def _adds_need(fragment: str, step: str, retriever, top5: dict[str, set[str]]) -> bool:
    top = _keyword_hits(retriever, fragment, 1)
    if not top:
        return False
    if step not in top5:
        top5[step] = set(_keyword_hits(retriever, step, 5))
    return top[0] not in top5[step]


_SPLIT_DEFAULT = "0"  # decided by the pre-registered blind rule (evals/PREREG-splitting.md)


class Planner:
    def __init__(
        self, catalog: Catalog, retriever: HybridRetriever, usage: UsageStore | None = None, floor: float = 0.35
    ) -> None:
        self.floor = floor
        self.whole_lead = 1
        self.step_gate = 20
        self.carry_app = True  # a later step that names no app inherits the app named earlier
        self.action_words = os.environ.get("QUIVER_ACTIONS", "hand")
        self.merge_steps = True
        # Request splitting by retrieval evidence (evals/PREREG-splitting.md), QUIVER_SPLIT.
        self.split_needs = os.environ.get("QUIVER_SPLIT", _SPLIT_DEFAULT) not in ("0", "", "off", "false")
        self.whole_first = True
        self.use_signals = True
        self._vocab: AppVocabulary | None = None
        self._vocab_key: tuple | None = None
        self.catalog = catalog
        self.retriever = retriever
        self.usage = usage
        # The usage lane (quiver.usage_lane): past requests as a calibrated channel of their own.
        # ``lane`` can be set directly (evaluation); otherwise it is fitted from ``usage``.
        self.use_lane = os.environ.get("QUIVER_USAGE_LANE", "1") not in ("0", "", "off", "false")
        self.lane: UsageLane | None = None
        self._lane_state: tuple | None = None
        # Evidence-absence fallback (quiver.prior), QUIVER_FALLBACK=0 turns it off.
        # How values in a request are matched to parameters: "regex" (the hand patterns in
        # quiver.signals) or "learned" (quiver.grounding). Learned won the outside ToolRet blind
        # sets but lost the demo blind sets, so by the pre-registered rule it stays opt-in
        # (evals/PREREG-real-server-fixes.md).
        self.grounding = os.environ.get("QUIVER_GROUNDING", "regex")
        # How a search's evidence is combined: "rrf" (fixed-weight rank fusion) or "learned"
        # (a logistic combination fitted on dev sets, quiver/data/fusion.json).
        self.fusion = os.environ.get("QUIVER_FUSION", "rrf")
        self.use_fallback = os.environ.get("QUIVER_FALLBACK", "1") not in ("0", "", "off", "false")
        self._prior = None

    def actions(self) -> set[str]:
        """Words that ask for something, learned from the catalog: the first word of every
        tool name ("list", "book", "cancel") and of every example request ("bounce",
        "ping", "catch"), which is how people actually start a request."""
        key = self.catalog.version
        if getattr(self, "_actions_key", None) != key:
            from quiver.text import split_identifier

            words: set[str] = set()
            for rec in self.catalog:
                toks = tokenize(split_identifier(rec.name))
                toks = [t for t in toks if t not in tokenize(rec.server)] or toks
                if toks:
                    words.add(toks[0])
                for ex in rec.expansions:
                    first = tokenize(ex)
                    if first:
                        words.add(first[0])
            if self.action_words == "hand":
                from quiver.text import LEXICON

                for w in LEXICON:
                    words.update(tokenize(w))
                words.update(tokenize(COMMON_VERBS))
            words -= {"get"} if len(words) > 3 else set()
            self._actions, self._actions_key = words, key
        return self._actions

    def vocab(self) -> AppVocabulary:
        key = (self.catalog.version, self.grounding)
        if self._vocab is None or self._vocab_key != key:
            self._vocab = AppVocabulary(self.catalog, literal_mode=self.grounding)
            self._vocab_key = key
        return self._vocab

    def _producers(self, rec, param: str, task: str):
        from quiver.signals import catalog_words, names_something

        key = (rec.qualified, param, names_something(task, catalog_words(self.catalog)), self.catalog.version,
               getattr(self.usage, "flow_version", 0))
        cache = self.__dict__.setdefault("_prod_cache", {})
        if key not in cache:
            if len(cache) > 5000:
                cache.clear()
            observed = [p for p, _ in self.usage.flow_producers(rec.qualified, param)] if self.usage else None
            cache[key] = producers_for(rec, param, self.catalog, task, observed)
        return cache[key]

    def literals(self, text: str) -> Literals:
        """The values in ``text`` and the parameters that take them (quiver.grounding)."""
        if not self.use_signals:
            return Literals(None, "", [], 0)
        if self.grounding == "regex":
            return RegexLiterals(self.catalog, text)
        from quiver.grounding import grounder_for

        observed = self.usage.arg_shapes() if self.usage else {}
        g = grounder_for(self.catalog, observed, getattr(self.usage, "shape_version", 0))
        return Literals(g, text, g.ground(text), len(self.catalog.servers()))

    FEATURES = ("rank", "lexical", "app", "task_app", "literal", "literal_rank")

    def _candidates(self, text: str, task_affinity: dict[str, int], entities: Literals):
        """Every candidate of one search with the evidence for it, before fusion:
        base ranking (rank and, for keyword retrieval, the score relative to the best), the app
        the request names (by words or by a value only that app takes), the app the rest of the
        task names, and whether the tool takes a value in the request."""
        base = self.retriever.search(text, 30)
        if not self.use_signals or not base:
            return base, None
        aff = self.vocab().affinity(text) or {}
        if entities and (not aff or self.grounding == "learned"):
            # A literal that only one app takes ("#design" -> a Slack channel, "PAY-12" ->
            # a Jira key, "facebook/react" -> the repo-docs server) names that app as clearly
            # as saying it. Learned grounding is evidence of its own, so it adds to the words.
            for s, n in entities.apps().items():
                aff[s] = aff.get(s, 0) + n
        paths: list[tuple[float, list[str]]] = [(1.0, [k for k, _ in base])]
        app_list: list[str] = []
        task_list: list[str] = []
        weak = False
        if aff:
            # The request names an app: that app's tools first, in retrieval order, then the rest.
            pref = [k for k, _ in base if (r := self.catalog.get(k)) and r.server in aff]
            # Tools of the named app that retrieval missed entirely still get a chance.
            seen = set(pref)
            extra = [q for q, _ in self.retriever.bm25.search(text, 60) if q not in seen
                     and (r := self.catalog.get(q)) and r.server in aff]
            app_list = pref + extra[:5]
            paths.append((1.0, app_list))
        elif task_affinity:
            task_list = [k for k, _ in base if (r := self.catalog.get(k)) and r.server in task_affinity]
            weak = any(v < 0 for v in task_affinity.values())
            paths.append((0.25 if weak else 0.5, task_list))
        fit: list[str] = []
        if entities:
            fit = entities.fit([k for k, _ in base])
            if fit:
                paths.append((0.5, fit))
        info = {"paths": paths, "base": base, "app": app_list, "task": task_list, "fit": fit}
        return base, info

    def features(self, text: str, info: dict) -> dict[str, list[float]]:
        base = info["base"]
        lex = dict(self.retriever.bm25.search(text, 60))
        top = max(lex.values()) if lex else 1.0
        rank = {k: i for i, (k, _) in enumerate(base, 1)}
        app, task, fit = set(info["app"]), set(info["task"]), {k: i for i, k in enumerate(info["fit"], 1)}
        keys = list(dict.fromkeys([k for k, _ in base] + info["app"] + info["fit"]))
        out = {}
        for k in keys:
            r = rank.get(k)
            out[k] = [20.0 / (20 + r) if r else 0.0, lex.get(k, 0.0) / top if top else 0.0,
                      1.0 if k in app else 0.0, 1.0 if k in task else 0.0, 1.0 if k in fit else 0.0,
                      20.0 / (20 + fit[k]) if k in fit else 0.0]
        return out

    def _search(self, text: str, task_affinity: dict[str, int], entities: Literals,
                limit: int = 15) -> list[tuple[str, float]]:
        base, info = self._candidates(text, task_affinity, entities)
        if info is None:
            return base[:15]
        if self.fusion == "learned":
            # A calibrated combination (scripts/train_fusion.py, fitted on dev sets): each kind of
            # evidence counts by a learned weight, and the lexical score's magnitude counts, so a
            # bonus channel cannot overturn a much stronger match.
            w = self.fusion_weights()
            scored = []
            for k, f in self.features(text, info).items():
                z = w["bias"] + sum(w[n] * x for n, x in zip(self.FEATURES, f, strict=True))
                scored.append((k, 1.0 / (1.0 + math.exp(-z))))
            return sorted(scored, key=lambda x: (-x[1], x[0]))[:limit]
        k_rrf = 20
        fused: dict[str, float] = {}
        for w, ranking in info["paths"]:
            for rank, key in enumerate(ranking, 1):
                fused[key] = fused.get(key, 0.0) + w / (k_rrf + rank)
        return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:limit]

    def fusion_weights(self) -> dict[str, float]:
        if getattr(self, "_fusion_w", None) is None:
            import json
            from pathlib import Path

            self._fusion_w = json.loads((Path(__file__).parent / "data" / "fusion.json").read_text())["weights"]
        return self._fusion_w

    def plan(self, task: str, max_tools: int = 8, exclude: set[str] | None = None) -> list[Pick]:
        lane = self._active_lane()
        picks = self._plan_main(task, max_tools, exclude, learned=lane is None)
        if lane is not None:
            picks = self._fuse_lane(lane, task, picks, max_tools, exclude or set())
        if not picks and self.use_fallback and len(self.catalog):
            picks = self._fallback(task, max_tools, exclude or set())
        return picks

    # ---------- no evidence: the prior channel ----------
    def _fallback(self, task: str, max_tools: int, exclude: set[str]) -> list[Pick]:
        """Retrieval found nothing: no word of the request is used by any tool (and no dense or
        sparse path matched). Calibrated on the dev sets (evals/PREREG-real-server-fixes.md §1):
        whenever any word matched, the main ranking beat the prior, so the prior is used exactly
        when there is no evidence at all, and the reasons say so."""
        from quiver.prior import PriorChannel

        if self._prior is None or self._prior.version != self.catalog.version:
            self._prior = PriorChannel(self.catalog)
        counts = self.usage.call_counts() if self.usage else {}
        return [Pick(t, s, [why]) for t, s, why in self._prior.rank(task, max_tools, counts, exclude)]

    # ---------- the usage lane ----------
    def _active_lane(self) -> UsageLane | None:
        if self.lane is not None:
            return self.lane if self.lane.active else None
        if not (self.use_lane and self.usage):
            return None
        size = self.usage.log_size()
        cat_key = (id(self.catalog), len(self.catalog))
        st = self._lane_state
        # Refit when the log has grown by 10% (at least 5 requests) or the catalog changed.
        if st is None or st[1] != cat_key or size >= max(st[0] + 5, st[0] * 1.1):
            lane = UsageLane().fit(self.usage.logged_requests())
            self._lane_state = (size, cat_key, lane)
        lane = self._lane_state[2]
        return lane if lane.active else None

    def _fuse_lane(self, lane: UsageLane, task: str, picks: list[Pick], max_tools: int,
                   exclude: set[str]) -> list[Pick]:
        def allowed(t: str) -> bool:
            return t in self.catalog and t not in exclude

        evidence = {t: p for t, p in lane.evidence(task).items() if allowed(t)}
        if not evidence:
            return picks
        if not lane.has_main_precision(max_tools):
            lane.fit_main_precision(
                max_tools, lambda q, k: [p.tool for p in self._plan_main(q, k, None, learned=False)],
                allowed=lambda t: t in self.catalog)
        by_tool = {p.tool: p for p in picks}
        out: list[Pick] = []
        for tool, fused, p in lane.fuse([p.tool for p in picks], evidence, max_tools, allowed):
            pick = by_tool.get(tool) or Pick(tool, fused, [])
            if p > 0:
                pick.reasons.append(f"used for similar past requests (p={p:.2f})")
            out.append(pick)
        return out

    def _step_search(
        self, task: str, exclude: set[str] | None = None
    ) -> tuple[list[str], Literals, dict[str, int], list[list[tuple[str, float]]]]:
        """The task's steps and each step's ranked candidates, as planning computes them."""
        exclude = exclude or set()
        actions = self.actions() if (self.use_signals and self.merge_steps) else None
        intents = decompose(task, actions=actions,
                            retriever=self.retriever if (actions is not None and self.split_needs) else None)
        entities = self.literals(task)
        task_aff = self.vocab().affinity(task) if self.use_signals else {}
        if hasattr(self.retriever, "prime"):
            self.retriever.prime([task, *intents])  # one embedding batch for the whole plan
        # A step that names no app inherits the task's apps only when no other step names
        # one: in "find TODOs in the code and file a GitHub issue", GitHub belongs to step 2.
        own = [self.vocab().affinity(i) if self.use_signals else {} for i in intents]
        claimed = set().union(*own) if own else set()
        per_intent: list[list[tuple[str, float]]] = []
        prev_server = None
        for intent, mine in zip(intents, own, strict=True):
            inherit = {} if (not mine and claimed and len(intents) > 1) else task_aff
            if self.use_signals and self.carry_app and not mine and not claimed and prev_server:
                # No step names an app: a follow-on step ("...and tell me the top story")
                # most likely continues in the app the previous step landed in.
                inherit = {prev_server: 1}
            ents = self.literals(intent)
            res = [(k, s) for k, s in self._search(intent, inherit, ents) if k not in exclude]
            per_intent.append(res)
            if res and (r0 := self.catalog.get(res[0][0])):
                prev_server = r0.server
        return intents, entities, task_aff, per_intent

    def step_tops(self, task: str) -> list[str]:
        """The top-ranked tool of every step the task is split into (one entry per step, so two
        steps with the same top tool count twice), using the same decomposition and per-step
        ranking as :meth:`plan`."""
        _, _, _, per_intent = self._step_search(task)
        return [res[0][0] for res in per_intent if res]

    def _plan_main(self, task: str, max_tools: int = 8, exclude: set[str] | None = None,
                   learned: bool = True) -> list[Pick]:
        exclude = exclude or set()
        intents, entities, task_aff, per_intent = self._step_search(task, exclude)
        whole_wide = [(k, s) for k, s in self._search(task, task_aff, entities, limit=40) if k not in exclude]
        whole = whole_wide[:15]
        # A step's pick must also make sense for the request as a whole (be in its wider
        # ranking): stops a detail fragment ("checking out on March 25th") from claiming a slot.
        gate = {k for k, _ in whole_wide[: self.step_gate]} if self.step_gate else None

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
                if entities.supplied(tool, param):
                    continue
                for prod in self._producers(rec, param, task):
                    if len(picks) < max_tools and prod.qualified not in exclude and prod.qualified not in picks:
                        add(prod.qualified, picks[tool].score * 0.98, f"provides {param} for {tool}")

        multi = len(intents) > 1
        lists: list[tuple[str, list[tuple[str, float]]]] = []
        if multi and self.whole_first:
            # The whole request first: the most reliable single ranking. Then every step.
            lists.append(("matches the whole task", whole))
        for idx, results in enumerate(per_intent):
            label = f"step {idx + 1}: {intents[idx][:60]}" if multi else "matches the task"
            lists.append((label, results))
        if multi and not self.whole_first:
            lists.append(("matches the whole task", whole))
        if os.environ.get("QUIVER_SUBSTITUTES") == "1":
            # Learned co-need (quiver.substitutes): candidates that are rarely needed together
            # with a tool ranked above them wait behind ones that are.
            from quiver.substitutes import Substitutes

            if getattr(self, "_subs", None) is None or self._subs.version != self.catalog.version:
                self._subs = Substitutes(self.catalog)
            lists = [(label, self._subs.reorder(res, [])) for label, res in lists]

        # 1. Learned from this user's history goes first: it is the strongest signal we have.
        if self.usage and learned:
            for k, s in self.usage.learned(task):
                if len(picks) < max_tools:
                    add(k, 1.0 + s, "you used it for a similar request")

        # 2. Coverage, then depth: rank 1 of every list, then rank 2 of every list, ...
        #    A list stops contributing once its scores fall below ``floor`` of its own best.
        #    The relative floor is calibrated for rank-fusion scores; learned fusion outputs
        #    probabilities that fall off much faster, so it fills the full depth instead.
        floor = 0.0 if self.fusion == "learned" else self.floor

        def fill(depths: range) -> None:
            for depth in depths:
                progressed = False
                for label, results in lists:
                    if len(picks) >= max_tools:
                        return
                    if len(results) <= depth:
                        continue
                    k, s = results[depth]
                    if depth >= 2 and s < floor * results[0][1]:
                        continue
                    if gate is not None and multi and label != "matches the whole task" and k not in gate:
                        continue
                    progressed = True
                    add(k, s if depth == 0 else s * 0.999, label)
                if not progressed:
                    return

        # The whole request's own top picks lead (it is the most reliable ranking), then
        # every step's best, then every step's second best, and so on.
        if multi:
            lead = self.whole_lead if self.whole_lead >= 1 else max(1, round(self.whole_lead * max_tools))
            for k, sc in whole[: int(lead)]:
                if len(picks) < max_tools:
                    add(k, sc, "matches the whole task")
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
