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
        empty = 0
        for k in (5, 10):
            comp = rec = 0.0
            for q, need in queries:
                got = [by_q[p.tool] for p in pl.plan(q, max_tools=k)]
                empty += k == 5 and not got
                c, r = score(got, need)
                comp += c
                rec += r
            cells[k] = (100 * comp / len(queries), 100 * rec / len(queries))
        name = f"{task}{'@' + str(offset) if offset else ''}"
        out[name] = {"c5": cells[5][0], "c10": cells[10][0], "r5": cells[5][1], "r10": cells[10][1],
                     "n": len(queries), "empty": empty}
        print(f"  {name:22} C@5 {cells[5][0]:5.1f}  C@10 {cells[10][0]:5.1f}  R@5 {cells[5][1]:5.1f}  "
              f"R@10 {cells[10][1]:5.1f}  empty {empty:3d}  ({len(recs)} tools, {time.time() - t0:.0f}s)",
              flush=True)


def demo(dense: str | None, out: dict, dev: bool = False) -> None:
    from quiver import evals
    from quiver.evals_blind import BLIND as B1
    from quiver.evals_blind2 import BLIND2
    from quiver.evals_blind3 import BLIND3
    from quiver.evals_blind4 import BLIND4

    sets = ((("heldout", evals.HELDOUT), ("tuned", evals.TASKS)) if dev else
            (("blind", B1), ("blind2", BLIND2), ("blind3", BLIND3), ("blind4", BLIND4)))
    for name, tasks in sets:
        row = {}
        for k in (3, 5, 8):
            s = evals.run(k, make_retriever(dense), tasks, True, True)[-1]
            row[k] = round(100 * s.complete)
        out[f"demo-{name}"] = row
        print(f"  demo {name:8} complete@3/5/8 {row[3]}/{row[5]}/{row[8]}  ({len(tasks)} tasks)", flush=True)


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
