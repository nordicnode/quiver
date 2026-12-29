"""Measurement runner for the real-server fixes (keyword mode unless --dense).

Sets (see evals/PREREG-real-server-fixes.md):
  dev   ToolRet restgpt-tmdb, restgpt-spotify, taskbench-daily, ultratool (200), apigen (200)
  blind ToolBench 0-200, ToolBench 200-400, toollens, reversechain, t-eval-step,
        autotools-music, apibank, appbench (200 each, seed 7)
  demo  demo blind sets 1-4 through the planner, k = 3/5/8

Features are switched by the environment variables the planner reads, so one runner
measures main and every variant the same way:

  python scripts/experiments/realfix_eval.py --sets dev,blind,demo --label main
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WT / "src"), str(WT / "scripts")]

from toolret_eval import load, score

from quiver.catalog import Catalog
from quiver.planner import Planner
from quiver.retrieval.hybrid import HybridRetriever

DEV = [("restgpt-tmdb", 300, 0), ("restgpt-spotify", 300, 0), ("taskbench-daily", 300, 0),
       ("ultratool", 200, 0), ("apigen", 200, 0)]
BLIND = [("toolbench", 200, 0), ("toolbench", 200, 200), ("toollens", 200, 0), ("reversechain", 200, 0),
         ("t-eval-step", 200, 0), ("autotools-music", 200, 0), ("apibank", 200, 0), ("appbench", 200, 0)]


def make_retriever(dense: str | None):
    if not dense:
        return HybridRetriever()
    from quiver.retrieval.dense import DenseIndex, FastEmbedder

    return HybridRetriever(DenseIndex(FastEmbedder(dense, cache_dir=str(WT.parent / "quiver" / ".cache" / "fe"))))


def _need_bucket(n: int) -> str:
    return str(n) if n < 4 else "4+"


def _demo_bucket(n: int) -> str:
    return str(n) if n < 3 else "3+"


def toolret(sets, data: Path, dense: str | None, out: dict) -> None:
    for task, limit, offset in sets:
        t0 = time.time()
        recs, queries = load(data, task, limit, 7, offset)
        cat = Catalog()
        for r in recs:
            cat.add(r)
        by_q = {r.qualified: r.source_id for r in recs}
        retr = make_retriever(dense)
        retr.build(recs)
        pl = Planner(cat, retr)
        cells = {}
        per_k: dict[int, list[tuple[bool, float, int]]] = {5: [], 10: []}
        empty = 0
        for k in (5, 10):
            comp = rec = 0.0
            for q, need in queries:
                got = [by_q[p.tool] for p in pl.plan(q, max_tools=k)]
                empty += k == 5 and not got
                c, r = score(got, need)
                comp += c
                rec += r
                per_k[k].append((c, r, len(need)))
            cells[k] = (100 * comp / len(queries), 100 * rec / len(queries))
        by_need = {}
        for bucket in ("1", "2", "3", "4+"):
            idx = [i for i, (_, need) in enumerate(queries) if _need_bucket(len(need)) == bucket]
            if not idx:
                continue
            by_need[bucket] = {
                "n": len(idx),
                "c5": 100 * sum(per_k[5][i][0] for i in idx) / len(idx),
                "c10": 100 * sum(per_k[10][i][0] for i in idx) / len(idx),
                "r5": 100 * sum(per_k[5][i][1] for i in idx) / len(idx),
                "r10": 100 * sum(per_k[10][i][1] for i in idx) / len(idx),
            }
        name = f"{task}{'@' + str(offset) if offset else ''}"
        out[name] = {"c5": cells[5][0], "c10": cells[10][0], "r5": cells[5][1], "r10": cells[10][1],
                     "n": len(queries), "empty": empty, "by_need": by_need}
        print(f"  {name:22} C@5 {cells[5][0]:5.1f}  C@10 {cells[10][0]:5.1f}  R@5 {cells[5][1]:5.1f}  "
              f"R@10 {cells[10][1]:5.1f}  empty {empty:3d}  ({len(recs)} tools, {time.time() - t0:.0f}s)",
              flush=True)
        for bucket, cell in by_need.items():
            print(f"    need {bucket:2} (n={cell['n']:3}): C@5 {cell['c5']:5.1f}  C@10 {cell['c10']:5.1f}  "
                  f"R@5 {cell['r5']:5.1f}  R@10 {cell['r10']:5.1f}", flush=True)


def _demo_loadouts(tasks, dense: str | None, k: int) -> list[list[str]]:
    from quiver import evals
    from quiver.planner import Planner

    records = evals.demo_records_expanded(True)
    cat = Catalog()
    for r in records:
        cat.add(r)
    retr = make_retriever(dense)
    retr.build(records)
    planner = Planner(cat, retr, None)
    planner.use_signals = True
    return [[p.tool for p in planner.plan(t, max_tools=k)] for t, _ in tasks]


def demo(dense: str | None, out: dict, dev: bool = False) -> None:
    from quiver import evals
    from quiver.evals_blind import BLIND as B1
    from quiver.evals_blind2 import BLIND2
    from quiver.evals_blind3 import BLIND3
    from quiver.evals_blind4 import BLIND4

    sets = ((("heldout", evals.HELDOUT), ("tuned", evals.TASKS)) if dev else
            (("blind", B1), ("blind2", BLIND2), ("blind3", BLIND3), ("blind4", BLIND4)))
    for name, tasks in sets:
        loadouts = {k: _demo_loadouts(tasks, dense, k) for k in (3, 5, 8)}
        row = {}
        for k in (3, 5, 8):
            comp = sum(all(n in set(got) for n in need)
                       for (_, need), got in zip(tasks, loadouts[k], strict=True))
            row[str(k)] = round(100 * comp / len(tasks))
        by_need = {}
        for bucket in ("1", "2", "3+"):
            idx = [i for i, (_, need) in enumerate(tasks) if _demo_bucket(len(need)) == bucket]
            if not idx:
                continue
            by_need[bucket] = {"n": len(idx), **{
                str(k): round(100 * sum(all(n in set(loadouts[k][i]) for n in tasks[i][1]) for i in idx)
                              / len(idx))
                for k in (3, 5, 8)}}
        out[f"demo-{name}"] = {**row, "by_need": by_need}
        print(f"  demo {name:8} complete@3/5/8 {row['3']}/{row['5']}/{row['8']}  ({len(tasks)} tasks)", flush=True)
        for bucket, cell in by_need.items():
            print(f"    need {bucket:2} (n={cell['n']:2}): complete@3/5/8 {cell['3']}/{cell['5']}/{cell['8']}",
                  flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="dev")
    ap.add_argument("--label", required=True)
    ap.add_argument("--dense", default=None)
    ap.add_argument("--data", default=str(WT.parent / "quiver" / ".cache" / "toolret"))
    ap.add_argument("--only", default="", help="comma list of task names to restrict to")
    a = ap.parse_args()
    out: dict = {}
    only = set(filter(None, a.only.split(",")))
    for s in a.sets.split(","):
        print(f"[{a.label}] {s}", flush=True)
        if s in ("demo", "demodev"):
            demo(a.dense, out, dev=s == "demodev")
        else:
            sets = [x for x in {"dev": DEV, "blind": BLIND}[s]
                    if not only or x[0] in only or f"{x[0]}@{x[2]}" in only]
            toolret(sets, Path(a.data), a.dense, out)
    dest = WT / "evals" / "real-fixes" / f"{a.label}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(dest.read_text()) if dest.exists() else {}
    old.update(out)
    dest.write_text(json.dumps(old, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
