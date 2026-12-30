"""The gateway core: catalog + retrieval + planner + usage memory + reducer + upstreams.

Transport-free: the MCP server (``server.py``) and the CLI both drive this class.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any, Self

from quiver.catalog import Catalog, ToolRecord
from quiver.config import Config
from quiver.loopguard import LoopGuard
from quiver.planner import Pick, Planner
from quiver.prior import FALLBACK_REASON
from quiver.reducer import ReducePolicy, Reducer, ResultStore
from quiver.retrieval.dense import DenseIndex, resolve_embedder
from quiver.retrieval.hybrid import HybridRetriever
from quiver.schema import slim
from quiver.security import (
    Allowance,
    ApprovalStore,
    Finding,
    definition,
    definition_diff,
    definition_fingerprint,
    model_view,
    screen,
)
from quiver.signals import is_read_only
from quiver.upstream import UpstreamPool
from quiver.usage import UsageStore

log = logging.getLogger(__name__)
DESC_LIMIT = 700
PARAM_DESC_LIMIT = 240


def slim_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Same schema, shorter: long descriptions trimmed and annotation-only keywords removed.

    Only schema-node keywords are touched: a parameter named ``examples`` or ``$comment``, or a
    ``default`` object with a ``description`` key, is data and passes through unchanged."""
    return slim(schema, PARAM_DESC_LIMIT)


def short_description(rec: ToolRecord, limit: int = DESC_LIMIT) -> str:
    d = " ".join((rec.description or "").split())
    return d if len(d) <= limit else d[: limit - 1] + "\u2026"


@dataclass
class CallOutcome:
    result: dict[str, Any]
    tool: str
    ms: int
    original_chars: int
    reduced_chars: int
    # The upstream's own result before reduction ({"content", "structuredContent"?}). Pipelines
    # wire later steps from it, so an item the reducer cut for the model can still be referenced.
    raw: dict[str, Any] | None = None


class Gateway:
    def __init__(self, config: Config, usage: UsageStore | None = None, pool=None, supervise: bool = True) -> None:
        self.config = config
        s = config.settings
        self.catalog = Catalog()
        embedder = resolve_embedder(s.dense_backend, s.dense_model, str(s.data_dir / "models"))
        dense = DenseIndex(embedder, s.data_dir / "vectors.json") if embedder else None
        self.retriever = HybridRetriever(dense)
        self.usage = usage or UsageStore(s.data_dir / "usage.sqlite", project=s.project)
        self.planner = Planner(self.catalog, self.retriever, self.usage)
        self.reducer = Reducer(ResultStore(s.data_dir / "results"), ReducePolicy(budget_chars=s.result_budget_chars))
        for tool, p in (s.policies or {}).items():
            self.reducer.policies[tool] = ReducePolicy(
                budget_chars=int(p.get("budget_chars", s.result_budget_chars)),
                fields=p.get("fields"),
                max_items=p.get("max_items"),
            )
        # ``pool`` replaces the live connections (quiver.snapshot.SnapshotPool for one-shot CLI
        # searches); a live pool also keeps the on-disk catalog snapshot current. One-shot CLI
        # commands pass ``supervise=False``: connect once, no heartbeat or reconnect loop.
        self.live = pool is None
        self.pool = pool or UpstreamPool(config.servers, s.call_timeout_s, heartbeat_s=s.heartbeat_s,
                                         supervise=supervise)
        self.pool.on_change = self._upstream_changed
        # Bumped whenever the catalog is rebuilt after startup (a server changed its tools,
        # went down or came back), so the MCP layer can tell clients their tool list changed.
        self.generation = 0
        self.findings: list[Finding] = []
        self.blocked: set[str] = set()
        self.allowances = [Allowance.parse(e) for e in s.allow_flagged]
        self.approvals = ApprovalStore(s.data_dir / "approvals.json") if s.pin_definitions else None
        # Tools whose definition changed since it was approved: qualified name -> what changed.
        self.held: dict[str, dict[str, Any]] = {}
        # The loadout is append-only and ordered: tools join at the end and never move, so a
        # client's prompt cache over the tool list stays valid as the loadout grows.
        self.loadout: list[str] = []
        self.on_loadout_change = None  # async callback set by the server
        self.loop_guard = LoopGuard()
        # Read-only call memo: (session, tool, canonical arguments) -> (time, result).
        self._memo: OrderedDict[tuple[str, str, str], tuple[float, dict[str, Any], Any]] = OrderedDict()
        self.memo_max = 512
        self.clock = time.monotonic
        self.memo_stats = {"hits": 0, "stored": 0, "cleared": 0}

    # ---------- lifecycle ----------
    async def __aenter__(self) -> Self:
        await self.pool.__aenter__()
        self.rebuild()
        self._write_snapshot()
        if hasattr(self.pool, "restamp"):
            # First-use approvals were just recorded from these very definitions.
            self.pool.restamp()
        for p in self.config.settings.pinned:
            rec = self.catalog.resolve(p)
            if rec and rec.qualified not in self.loadout:
                self.loadout.append(rec.qualified)
        if self.config.settings.expose == "loadout" and self.config.settings.warm_start:
            for q in self.usage.favourites(self.config.settings.warm_start):
                if q in self.catalog and q not in self.loadout:
                    self.loadout.append(q)
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.pool.__aexit__(*exc)

    def rebuild(self) -> None:
        """Screen every upstream tool and index what passes. The catalog holds each tool's
        sanitised model view (``security.model_view``), so nothing the gateway shows a model,
        in tool lists, search answers or error hints, is unscreened upstream text."""
        if self.approvals is not None:
            self.approvals.reload()  # approvals other Quiver processes saved meanwhile
        # A first-use approval can lose to a different definition another process recorded
        # first (ApprovalStore.save); screening again then holds that tool. Twice is enough:
        # after a save the in-memory approvals match the file.
        for _ in range(2):
            if not self._screen_and_index():
                return

    def _screen_and_index(self) -> bool:
        """One pass of :meth:`rebuild`; True when approvals changed under it and it must run again."""
        catalog = Catalog()
        findings: list[Finding] = []
        blocked: set[str] = set()
        held: dict[str, dict[str, Any]] = {}
        dirty = False
        records = self.pool.all_tools()
        names: dict[str, set[str]] = {}
        for r in records:
            names.setdefault(r.server, set()).update((r.qualified, r.name))
        everything = frozenset().union(*names.values()) if names else frozenset()
        for rec in records:
            # Other servers' tool names (a name this server shares is its own, not a reference).
            others = everything - names[rec.server]
            f = screen(rec, others)
            findings.extend(f)
            allow = next((a for a in self.allowances if a.covers(rec)), None)
            if any(x.level == "high" for x in f):
                if allow is None:
                    blocked.add(rec.qualified)
                    log.warning("blocked %s: %s", rec.qualified, "; ".join(x.reason for x in f if x.level == "high"))
                    continue
                log.warning("allowed despite findings (allow_flagged %s): %s", allow.name, rec.qualified)
            if self.approvals is not None:
                state, entry = self.approvals.check(rec)
                if state == "new" or (state == "changed" and allow is not None and allow.fingerprint):
                    # First sight (trust on first use), or the config names this exact definition.
                    self.approvals.approve(rec, "first use" if state == "new" else "allow_flagged")
                    dirty = True
                elif state == "changed":
                    assert entry is not None
                    diff = definition_diff(entry["definition"], definition(rec))
                    held[rec.qualified] = {"server": rec.server, "tool": rec.name, "changes": diff,
                                           "approved_fingerprint": entry["fingerprint"][:16],
                                           "fingerprint": definition_fingerprint(rec)[:16]}
                    findings.append(Finding(rec.qualified, "high", "definition changed since it was approved "
                                            f"({', '.join(diff) or 'details'}); run quiver approve"))
                    log.warning("held %s: its definition changed since it was approved (%s)",
                                rec.qualified, ", ".join(diff))
                    continue
            catalog.add(model_view(rec, others))
        if dirty and self.approvals is not None and self.approvals.save():
            return True
        self.catalog, self.findings, self.blocked, self.held = catalog, findings, blocked, held
        self.planner.catalog = self.catalog
        from quiver.expand import Expander

        self.expander = Expander(self.config.settings.data_dir / "expansions.json")
        n = self.expander.apply(list(self.catalog))
        if n:
            log.info("example requests attached to %d tools", n)
        t0 = time.perf_counter()
        self.retriever.build(list(self.catalog))
        log.info("indexed %d tools (%s) in %.2fs", len(self.catalog), self.retriever.mode, time.perf_counter() - t0)
        return False

    async def _upstream_changed(self, up) -> None:
        """An upstream's tools changed while serving: screen and check them again. A changed
        definition is held (rug pull); a server that is down has no tools until it is back.
        The loadout keeps its order, and names that are gone simply aren't listed for now."""
        self.rebuild()
        self._write_snapshot()
        self._memo.clear()  # remembered results may no longer hold
        self.generation += 1
        log.info("catalog rebuilt after a change on %s: %d tools, %d held", up.name, len(self.catalog), len(self.held))

    def _write_snapshot(self) -> None:
        if self.live and self.config.servers:
            from quiver.snapshot import write_snapshot

            write_snapshot(self.config, self.pool)

    def approve(self, names: list[str] | None = None) -> list[str]:
        """Approve the current definition of held tools (all of them when ``names`` is None)
        and rebuild. Returns the qualified names approved."""
        if self.approvals is None:
            return []
        want = None if names is None else set(names)
        done = []
        for rec in self.pool.all_tools():
            q = rec.qualified
            if q in self.held and (want is None or want & {q, f"{rec.server}.{rec.name}", f"{rec.server}/{rec.name}"}):
                self.approvals.approve(rec, "user")
                done.append(q)
        if done:
            self.approvals.save()
            self.rebuild()
            self._write_snapshot()
        return done

    # ---------- discovery ----------
    def describe(self, rec: ToolRecord, full_schema: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {"name": rec.qualified, "server": rec.server, "description": short_description(rec)}
        if full_schema:
            d["input_schema"] = slim_schema(rec.input_schema)
        if rec.read_only is not None:
            d["read_only"] = rec.read_only
        if rec.output_schema:
            d["returns"] = _shape(rec.output_schema)
        return d

    async def find(
        self, task: str, max_tools: int | None = None, load: bool = True, session: str = "default", explain: bool = False
    ) -> dict[str, Any]:
        max_tools = max(1, min(max_tools or self.config.settings.max_tools, 20))
        self.usage.record_query(session, task)
        picks: list[Pick] = self.cap_per_server(task, self.planner.plan(task, max_tools=max_tools), max_tools)
        tools = []
        for p in picks:
            rec = self.catalog.get(p.tool)
            if not rec:
                continue
            item = self.describe(rec)
            if explain:
                item["why"] = p.reasons
                item["score"] = round(p.score, 4)
            tools.append(item)
        added = []
        if load and self.config.settings.expose == "loadout":
            for p in picks:
                if p.tool not in self.loadout:
                    self.loadout.append(p.tool)
                    added.append(p.tool)
            if added and self.on_loadout_change:
                await self.on_loadout_change(added)
        out: dict[str, Any] = {"tools": tools}
        picked = {p.tool for p in picks}
        shortcuts = [x for x in self.shortcuts() if x["steps"][0] in picked]
        if shortcuts:
            out["your_usual_sequences"] = shortcuts[:3]
            out["tip"] = "You often run these steps in this order; quiver_pipeline can run them in one call."
        if added:
            out["loaded"] = added
            out["note"] = (
                "These tools are now in your tool list. If your client does not refresh tool lists, "
                "call them through quiver_call with the same name and arguments."
            )
        elif not tools:
            out["note"] = "Nothing matched. Try describing the outcome you want in plain words, or call quiver_catalog."
        if tools and all(any(r.startswith(FALLBACK_REASON) for r in p.reasons) for p in picks):
            out["fallback"] = True
            out["note"] = ("No tool uses the words of this request, so these are a best guess: the closest by "
                           "spelling and your most used tools, one per server. If none fits, search again "
                           "with other words or call quiver_catalog.")
        return out

    def cap_per_server(self, task: str, picks: list[Pick], k: int) -> list[Pick]:
        """At most ``max_per_server`` of the ``k`` slots for one server, unless the task names
        that server. One server's tools, however many or however worded, can't crowd every
        other server out of a loadout ("tool flooding"); freed slots go to the planner's next
        picks from other servers.

        Only the server's configured name in the user's words lifts the cap. Words learned from
        tool descriptions (the planner's app vocabulary) are not trusted for this: a flooding
        server writes those descriptions itself.

        With ``settings.named_server_cap`` on, a named server is not uncapped: its cap is
        ``max(max_per_server, number of steps whose top tool is on that server)``, its name
        match is case-insensitive ("GitHub" names ``github``), and its step-top tools lead the
        refill. Off by default (measured losses at small k; evals/PREREG-named-server-cap.md).
        """
        m = self.config.settings.max_per_server
        m = max(1, -(-3 * k // 5)) if m is None else m  # default: 60% of the loadout (5 of 8)
        if m <= 0:
            return picks
        from quiver.text import split_identifier, tokenize

        def server(p: Pick) -> str:
            rec = self.catalog.get(p.tool)
            return rec.server if rec else ""

        if not self.config.settings.named_server_cap:
            words = set(tokenize(task))

            def capped(server: str) -> bool:
                return not (set(tokenize(split_identifier(server))) & words)

            if all(n <= m or not capped(s) for s, n in Counter(server(p) for p in picks).items()):
                return picks
            kept: list[Pick] = []
            per: Counter[str] = Counter()
            # Refill from the planner's longer list, then from plain retrieval (a flood can fill
            # the planner's longer list too).
            more = [Pick(q, score, ["filled after the per-server cap"])
                    for q, score in self.retriever.search(task, 60) if q in self.catalog]
            for p in [*picks, *self.planner.plan(task, max_tools=min(2 * k, 40)), *more]:
                s = server(p)
                if len(kept) >= k or any(x.tool == p.tool for x in kept) or (per[s] >= m and capped(s)):
                    continue
                per[s] += 1
                kept.append(p)
            log.info("per-server cap (%d of %d) applied to a loadout for: %s", m, k, task[:80])
            return kept

        words = set(tokenize(task.lower()))

        def named(server: str) -> bool:
            return bool(set(tokenize(server.lower())) & words)

        # Count the planner's own steps whose top tool is on a server the task names.
        named_servers = {s for s in self.catalog.servers() if named(s)}
        step_counts: Counter[str] = Counter()
        step_tops: set[str] = set()
        if named_servers:
            for tool in self.planner.step_tops(task):
                rec = self.catalog.get(tool)
                if rec and rec.server in named_servers:
                    step_counts[rec.server] += 1
                    step_tops.add(tool)
        caps = {s: max(m, n) for s, n in step_counts.items()}

        def limit(s: str) -> int:
            return caps.get(s, m)

        if all(n <= limit(s) for s, n in Counter(server(p) for p in picks).items()):
            return picks
        kept = []
        per = Counter()
        # Refill from the planner's longer list, then from plain retrieval (a flood can fill
        # the planner's longer list too).
        more = [Pick(q, score, ["filled after the per-server cap"]) for q, score in self.retriever.search(task, 60)
                if q in self.catalog]
        candidates = [*picks, *self.planner.plan(task, max_tools=min(2 * k, 40)), *more]
        # A named server's step-top tools lead the refill, so the cap can't fill up with that
        # server's other tools and drop the steps it is the top choice for.
        ordered = [p for p in candidates if p.tool in step_tops] + [p for p in candidates if p.tool not in step_tops]
        for p in ordered:
            s = server(p)
            if len(kept) >= k or any(x.tool == p.tool for x in kept) or per[s] >= limit(s):
                continue
            per[s] += 1
            kept.append(p)
        log.info("per-server cap (%d of %d) applied to a loadout for: %s", m, k, task[:80])
        return kept

    def catalog_overview(self, server: str | None = None) -> dict[str, Any]:
        if server:
            return {
                "server": server,
                "tools": [{"name": r.qualified, "summary": r.one_line()} for r in self.catalog if r.server == server],
            }
        return {"servers": self.catalog.servers(), "total_tools": len(self.catalog), "status": self.pool.status()}

    # ---------- calls ----------
    async def call(self, name: str, arguments: dict[str, Any] | None, session: str = "default") -> CallOutcome:
        rec = self.catalog.resolve(name)
        if rec is None:
            return await self._heal_unknown(name, arguments, session)
        missing = _missing_required(rec, arguments or {})
        if missing:
            # Don't bother the upstream: say exactly what is missing, with the schema.
            msg = (
                f"{rec.qualified} needs {', '.join(missing)}. Expected arguments: "
                f"{json.dumps(slim_schema(rec.input_schema), separators=(',', ':'))}"
            )
            hint = self._producer_hint(rec, missing)
            if hint:
                msg += f" To get {', '.join(missing)}, call {hint} first."
            return CallOutcome({"content": [{"type": "text", "text": msg}], "isError": True}, rec.qualified, 0, 0, 0)
        memo_key = None
        ttl = self.config.settings.memo_ttl_s
        if ttl > 0:
            if is_read_only(rec):
                memo_key = (session, rec.qualified, json.dumps(arguments or {}, sort_keys=True, default=str))
                hit = self._memo.get(memo_key)
                if hit and self.clock() - hit[0] <= ttl:
                    return self._memo_answer(rec, arguments, session, hit)
            else:
                self._forget_session(session)  # a write may change what any earlier read returned
        t0 = time.perf_counter()
        try:
            raw = await self.pool.call(rec.server, rec.name, arguments or {})
        except TimeoutError:
            raw = {"content": [{"type": "text", "text": f"{rec.qualified} timed out."}], "isError": True}
        except Exception as e:
            raw = {"content": [{"type": "text", "text": f"{rec.qualified} failed: {type(e).__name__}: {e}"}], "isError": True}
        ms = int((time.perf_counter() - t0) * 1000)
        red = self.reducer.reduce(rec.qualified, raw.get("content", []), raw.get("structuredContent"))
        result: dict[str, Any] = {"content": red.content}
        if red.structured is not None:
            result["structuredContent"] = red.structured
        if raw.get("isError"):
            result["isError"] = True
            # Self-healing: an upstream error gets the schema attached, so the model can fix
            # its arguments in one step instead of guessing.
            result["content"] = result["content"] + [{
                "type": "text",
                "text": f"[quiver: {rec.qualified} expects {json.dumps(slim_schema(rec.input_schema), separators=(',', ':'))}]",
            }]
        nudge = self.loop_guard.check(session, rec.qualified, arguments or {}, raw.get("content", []), self.loadout)
        if nudge:
            result["content"] = result["content"] + [{"type": "text", "text": nudge}]
        self.usage.record_call(session, rec.qualified, not raw.get("isError"), red.original_chars, ms,
                               arguments=arguments or {}, result=raw)
        if memo_key and not raw.get("isError"):
            self._memo[memo_key] = (self.clock(), copy.deepcopy(result), copy.deepcopy(raw))
            self._memo.move_to_end(memo_key)
            self.memo_stats["stored"] += 1
            while len(self._memo) > self.memo_max:
                self._memo.popitem(last=False)
        if rec.qualified not in self.loadout and self.config.settings.expose == "loadout":
            self.loadout.append(rec.qualified)
            if self.on_loadout_change:
                await self.on_loadout_change([rec.qualified])
        return CallOutcome(result, rec.qualified, ms, red.original_chars, red.reduced_chars, raw=raw)

    def _memo_answer(self, rec: ToolRecord, arguments, session: str, hit) -> CallOutcome:
        at, stored, raw = hit
        self.memo_stats["hits"] += 1
        result = copy.deepcopy(stored)
        age = max(0, int(self.clock() - at))
        result["content"] = list(result.get("content") or []) + [{
            "type": "text",
            "text": f"[quiver: same call {age}s ago; this is that result, not fetched again.]",
        }]
        nudge = self.loop_guard.check(session, rec.qualified, arguments or {}, raw.get("content", []), self.loadout)
        if nudge:
            result["content"].append({"type": "text", "text": nudge})
        return CallOutcome(result, rec.qualified, 0, 0, 0, raw=copy.deepcopy(raw))

    def _forget_session(self, session: str) -> None:
        stale = [k for k in self._memo if k[0] == session]
        for k in stale:
            del self._memo[k]
        if stale:
            self.memo_stats["cleared"] += len(stale)

    async def _heal_unknown(self, name: str, arguments: dict[str, Any] | None, session: str) -> CallOutcome:
        """The model called a tool that doesn't exist. Find what it meant and load it."""
        if name in self.blocked:
            msg = f"Tool {name!r} is blocked: its description failed the safety screen."
            return CallOutcome({"content": [{"type": "text", "text": msg}], "isError": True}, name, 0, 0, 0)
        if name in self.held:
            msg = (f"Tool {name!r} is on hold: its definition changed since it was approved. "
                   "The user can review the change with `quiver status` and allow it with `quiver approve`.")
            return CallOutcome({"content": [{"type": "text", "text": msg}], "isError": True}, name, 0, 0, 0)
        guess = name.replace("__", " ").replace("_", " ").replace("-", " ")
        if arguments:
            guess += " " + " ".join(str(k) for k in arguments)
        picks = self.planner.plan(guess, max_tools=3)
        if not picks:
            msg = f"Unknown tool {name!r}. Use quiver_find_tools to look tools up."
            return CallOutcome({"content": [{"type": "text", "text": msg}], "isError": True}, name, 0, 0, 0)
        best = self.catalog.get(picks[0].tool)
        added = []
        if self.config.settings.expose == "loadout":
            for p in picks:
                if p.tool not in self.loadout:
                    self.loadout.append(p.tool)
                    added.append(p.tool)
            if added and self.on_loadout_change:
                await self.on_loadout_change(added)
        others = ", ".join(p.tool for p in picks[1:])
        msg = (
            f"There is no tool named {name!r}. The closest is {best.qualified}: {short_description(best, 200)} "
            f"Arguments: {json.dumps(slim_schema(best.input_schema), separators=(',', ':'))}."
            + (f" Also possible: {others}." if others else "")
            + (" These are now in your tool list." if added else "")
        )
        return CallOutcome({"content": [{"type": "text", "text": msg}], "isError": True}, name, 0, 0, 0)

    def _producer_hint(self, rec: ToolRecord, missing: list[str]) -> str | None:
        from quiver.signals import producers_for

        for p in missing:
            observed = [q for q, _ in self.usage.flow_producers(rec.qualified, p)]
            prods = producers_for(rec, p, self.catalog, observed=observed)
            if prods:
                return prods[0].qualified
        return None

    def loadout_records(self) -> list[ToolRecord]:
        return [r for q in self.loadout if (r := self.catalog.get(q))]

    def shortcuts(self) -> list[dict[str, Any]]:
        return [
            {"steps": list(seq), "times_seen": n}
            for seq, n in self.usage.frequent_sequences()
            if all(s in self.catalog for s in seq)
        ][:10]


def _missing_required(rec: ToolRecord, args: dict[str, Any]) -> list[str]:
    """Required parameters the call leaves out. Only presence is checked: "" or null can be a
    legitimate value (an empty query, a nullable field), and judging values is the schema's
    and the upstream's job."""
    req = (rec.input_schema or {}).get("required") or []
    return [p for p in req if isinstance(p, str) and p not in args]


def _shape(schema: dict[str, Any], depth: int = 0) -> Any:
    """A compact picture of what a tool returns ("return-shape hint")."""
    t = schema.get("type")
    if depth > 2:
        return t or "any"
    if t == "object" and "properties" in schema:
        return {k: _shape(v, depth + 1) for k, v in list(schema["properties"].items())[:12]}
    if t == "array" and isinstance(schema.get("items"), dict):
        return [_shape(schema["items"], depth + 1)]
    return t or "any"
