"""How long does Quiver take to pick a loadout? Measures planner latency per request.

    python scripts/bench_latency.py                    # demo fleet, keyword and hybrid
    python scripts/bench_latency.py --toolret ultratool --data .cache/toolret

Reports index build time and p50 / p95 / max per request (warm: the first call is a warm-up).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from quiver.catalog import Catalog
from quiver.planner import Planner
from quiver.retrieval.hybrid import HybridRetriever


def corpus(args):
    if args.toolret:
        from toolret_eval import load

        recs, qs = load(Path(args.data), args.toolret, args.limit, 7)
        return f"ToolRet {args.toolret}", recs, [q for q, _ in qs]
    from quiver.demo import demo_records
    from quiver.evals import HELDOUT, TASKS
    from quiver.evals_blind import BLIND

    return "demo fleet", demo_records(), [q for q, _ in TASKS + HELDOUT + BLIND]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toolret", default="")
    ap.add_argument("--data", default=".cache/toolret")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--dense", default="snowflake/snowflake-arctic-embed-m")
    ap.add_argument("-k", type=int, default=8)
    args = ap.parse_args()
    name, recs, queries = corpus(args)
    cat = Catalog()
    for r in recs:
        cat.add(r)
    setups = [("keyword-only", lambda: HybridRetriever())]
    if args.dense != "none":
        from quiver.retrieval.dense import DenseIndex, FastEmbedder

        emb = FastEmbedder(args.dense, cache_dir=str(Path(args.data) / "fe"))
        setups.append((f"hybrid ({args.dense.split('/')[-1]})", lambda: HybridRetriever(DenseIndex(emb))))
    print(f"{name}: {len(recs)} tools, {len(queries)} requests, k={args.k}")
    for label, make in setups:
        retr = make()
        t0 = time.perf_counter()
        retr.build(recs)
        build = time.perf_counter() - t0
        planner = Planner(cat, retr)
        planner.plan(queries[0], max_tools=args.k)  # warm-up
        times = []
        for q in queries:
            t = time.perf_counter()
            planner.plan(q, max_tools=args.k)
            times.append((time.perf_counter() - t) * 1000)
        times.sort()
        p95 = times[int(0.95 * (len(times) - 1))]
        print(f"  {label:34} build {build:6.1f}s   p50 {statistics.median(times):6.1f} ms   "
              f"p95 {p95:6.1f} ms   max {times[-1]:6.1f} ms", flush=True)


if __name__ == "__main__":
    main()
