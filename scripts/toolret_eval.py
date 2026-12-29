"""Outside benchmark: ToolRet (Shi et al., 2025, arXiv:2503.01763), the public tool-retrieval suite.

Quiver was built and tuned on its own demo fleet. ToolRet checks whether that carries over to
tools and requests written by other people. For each chosen ToolRet task the corpus is that
task's own tool set (the way a gateway sees one user's servers, rather than ToolRet's pooled
43k-tool corpus), and each request needs one or more of those tools.

    python scripts/toolret_eval.py --data .cache/toolret --tasks restgpt-tmdb,ultratool -k 5,10

Metrics, per request: complete@k (every labelled tool in the top k) and recall@k.
No LLM-written examples here: those would have to be generated for thousands of tools.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pyarrow.parquet as pq

from quiver.catalog import Catalog, ToolRecord
from quiver.planner import Planner
from quiver.retrieval.bm25 import BM25Index
from quiver.retrieval.hybrid import HybridRetriever


def prefix(tool_id: str) -> str:
    return re.sub(r"_?\d+$", "", tool_id)


def to_record(server: str, tool_id: str, doc: str) -> ToolRecord:
    try:
        d = json.loads(doc)
    except ValueError:
        d = {"description": doc}
    if not isinstance(d, dict):
        d = {"description": str(d)}
    name = str(d.get("name") or d.get("api_name") or d.get("tool_name") or tool_id)
    desc = str(d.get("description") or d.get("desc") or "")
    if d.get("url"):
        desc = f"{desc} ({d.get('method', '')} {d['url']})".strip()
    params = d.get("parameters") or d.get("doc_arguments") or d.get("arguments") or {}
    if not isinstance(params, dict) or "properties" not in params:
        props, required = {}, []
        items = params if isinstance(params, list) else ([params] if isinstance(params, dict) else [])
        # ToolBench (RapidAPI) docs list their arguments as required_parameters / optional_parameters.
        tagged = [(p, True) for p in (d.get("required_parameters") or [])]
        tagged += [(p, False) for p in (d.get("optional_parameters") or [])]
        tagged += [(p, bool(isinstance(p, dict) and p.get("required"))) for p in items]
        for p, is_required in tagged:
            if isinstance(p, dict) and p.get("name"):
                spec = {"type": "string", "description": str(p.get("description", ""))}
                if p.get("default") not in (None, ""):
                    spec["default"] = p["default"]
                props[str(p["name"])] = spec
                if is_required:
                    required.append(str(p["name"]))
        params = {"type": "object", "properties": props}
        if required:
            params["required"] = sorted(set(required))
    # REST tools: path parameters ("/tv/{tv_id}/credits") are required arguments.
    path_params = re.findall(r"\{(\w+)\}", str(d.get("url", "")))
    if path_params:
        params = dict(params)
        params["properties"] = {**params.get("properties", {}),
                                **{p: {"type": "string"} for p in path_params}}
        params["required"] = sorted(set(params.get("required") or []) | set(path_params))
    rec = ToolRecord(server=server, name=re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:60] or tool_id,
                     description=desc[:1500], input_schema=params)
    rec.source_id = tool_id  # type: ignore[attr-defined]
    return rec


def load(data: Path, task: str, limit: int, seed: int, offset: int = 0):
    tools: dict[str, str] = {}
    for f in glob.glob(str(data / "tools_*.parquet")):
        for r in pq.read_table(f).to_pylist():
            tools[r["id"]] = r["documentation"]
    rows = pq.read_table(data / f"q_{task}.parquet").to_pylist()
    random.Random(seed).shuffle(rows)
    # Same shuffle for every offset, so --offset 200 --limit 200 is the next 200 requests after
    # the first 200: a fresh slice for checking a result found on the first.
    rows = rows[offset:offset + limit]
    queries = [(r["query"], [lab["id"] for lab in json.loads(r["labels"])]) for r in rows]
    prefixes = {prefix(i) for _, ids in queries for i in ids}
    recs, seen = [], set()
    for tid, doc in tools.items():
        if prefix(tid) in prefixes:
            rec = to_record(task.split("-")[0], tid, doc)
            # Unique names within the corpus.
            base, n = rec.name, 1
            while rec.name in seen:
                n += 1
                rec.name = f"{base}_{n}"
            seen.add(rec.name)
            recs.append(rec)
    return recs, queries


def usage_log(data: Path, task: str, spec: str, seed: int, offset: int, limit: int):
    """(request, tool ids) pairs standing in for a usage log: ``OFFSET:LIMIT`` of the task's
    requests in the same seed order, or a JSONL file of ``{"query": ..., "tools": [...]}``."""
    if ":" not in spec:
        with open(spec, encoding="utf-8") as f:
            return [(r["query"], list(r["tools"])) for r in map(json.loads, f) if r]
    lo, n = (int(x) for x in spec.split(":"))
    if lo < offset + limit and offset < lo + n:
        raise SystemExit("--usage-log overlaps the evaluated slice")
    rows = pq.read_table(data / f"q_{task}.parquet").to_pylist()
    random.Random(seed).shuffle(rows)
    return [(r["query"], [lab["id"] for lab in json.loads(r["labels"])]) for r in rows[lo:lo + n]]


def score(ranked: list[str], need: list[str]) -> tuple[bool, float]:
    got = set(ranked)
    hit = sum(1 for n in need if n in got)
    return hit == len(need), hit / len(need)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".cache/toolret")
    ap.add_argument("--tasks", default="restgpt-tmdb,restgpt-spotify,taskbench-daily,ultratool")
    ap.add_argument("-k", default="5,10")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--offset", type=int, default=0, help="skip this many (shuffled) requests first")
    ap.add_argument("--dense", default=os.environ.get("QUIVER_DENSE_MODEL") or "snowflake/snowflake-arctic-embed-m",
                    help="fastembed model or exported model directory; 'none' for keyword-only")
    ap.add_argument("--max-dense-tools", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sparse", action="store_true", help="also run keyword + learned sparse")
    ap.add_argument("--usage-log", default="",
                    help="seed Quiver's usage memory and add a 'keyword + usage lane' setup: OFFSET:LIMIT of the "
                         "same task's requests (same seed order, must not overlap the evaluated slice) or a "
                         "JSONL file of {query, tools}; results are also split by whether the tools were logged")
    args = ap.parse_args()
    ks = [int(k) for k in args.k.split(",")]
    for task in args.tasks.split(","):
        recs, queries = load(Path(args.data), task, args.limit, args.seed, args.offset)
        cat = Catalog()
        for r in recs:
            cat.add(r)
        by_q = {r.qualified: r.source_id for r in recs}  # type: ignore[attr-defined]
        base = BM25Index()
        base.build(recs)
        setups: list[tuple[str, object]] = [("baseline BM25, top-k", None)]
        kw = HybridRetriever()
        kw.build(recs)
        setups.append(("quiver keyword-only planner", Planner(cat, kw)))
        if args.dense != "none" and len(recs) <= args.max_dense_tools:
            from quiver.retrieval.dense import DenseIndex, FastEmbedder

            hy = HybridRetriever(DenseIndex(FastEmbedder(args.dense, cache_dir=str(Path(args.data) / "fe"))))
            t0 = time.time()
            hy.build(recs)
            print(f"  (embedded {len(recs)} tools in {time.time() - t0:.0f}s)", file=sys.stderr)
            setups.append(("quiver hybrid planner", Planner(cat, hy)))
            if args.sparse:
                from quiver.retrieval.sparse import SparseIndex

                hs = HybridRetriever(hy.dense, sparse=SparseIndex(cache_dir=str(Path(args.data) / "fe")))
                hs.build(recs)
                setups.append(("quiver hybrid + learned sparse", Planner(cat, hs)))
        logged: set[str] | None = None
        if args.usage_log:
            from quiver.usage import UsageStore

            logs = usage_log(Path(args.data), task, args.usage_log, args.seed, args.offset, args.limit)
            to_q = {v: k for k, v in by_q.items()}
            store = UsageStore()
            store.seed_requests([(q, [to_q.get(t, t) for t in ids]) for q, ids in logs])
            logged = {t for _, ids in logs for t in ids}
            lane_planner = Planner(cat, kw, store)
            lane_planner.use_lane = True
            setups.append(("quiver keyword + usage lane", lane_planner))
            print(f"  (usage memory seeded with {len(logs)} logged requests)", file=sys.stderr)
        if args.sparse:
            from quiver.retrieval.sparse import SparseIndex

            sp = HybridRetriever(sparse=SparseIndex(cache_dir=str(Path(args.data) / "fe")))
            t0 = time.time()
            sp.build(recs)
            print(f"  (sparse-encoded {len(recs)} tools in {time.time() - t0:.0f}s)", file=sys.stderr)
            setups.append(("quiver keyword + learned sparse", Planner(cat, sp)))
        multi = sum(len(n) > 1 for _, n in queries)
        span = f"requests {args.offset}-{args.offset + len(queries)}" if args.offset else f"{len(queries)} requests"
        print(f"\n{task}: {span} ({multi} multi-tool), {len(recs)} tools")
        groups = {"": [True] * len(queries)}
        if logged is not None:
            seen = [all(t in logged for t in need) for _, need in queries]
            groups[f"seen in log ({sum(seen)})"] = seen
            groups[f"unseen ({len(seen) - sum(seen)})"] = [not x for x in seen]
        for label, planner in setups:
            t0 = time.time()
            results: dict[int, list[tuple[bool, float]]] = {}
            for k in ks:
                res = []
                for q, need in queries:
                    if planner is None:
                        ranked = [by_q[x] for x, _ in base.search(q, k, expand=False)]
                    else:
                        ranked = [by_q[p.tool] for p in planner.plan(q, max_tools=k)]
                    res.append(score(ranked, need))
                results[k] = res
            ms = (time.time() - t0) / (len(queries) * len(ks)) * 1000
            for gname, mask in groups.items():
                cells = []
                for k in ks:
                    sel = [x for x, m in zip(results[k], mask, strict=True) if m]
                    if sel:
                        comp = sum(c for c, _ in sel) / len(sel)
                        rec = sum(r for _, r in sel) / len(sel)
                        cells.append(f"@{k} complete {comp:5.1%} recall {rec:5.1%}")
                if not cells:
                    continue
                name = f"{label}, {gname}" if gname else label
                tail = "" if gname else f"   ({ms:.0f} ms/request)"
                print(f"  {name:30} " + "   ".join(cells) + tail, flush=True)

if __name__ == "__main__":
    main()
