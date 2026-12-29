"""Calibrate the evidence floor of the prior fallback on the dev sets only (keyword mode).

For each dev request: its evidence share, and whether main's and the prior channel's top-5
hit a needed tool (any-hit) or all of them (complete). Printed per share bucket.
"""
import sys
from collections import defaultdict
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WT / "src"), str(WT / "scripts")]
from realfix_eval import DEV  # noqa: E402
from toolret_eval import load  # noqa: E402

from quiver.catalog import Catalog  # noqa: E402
from quiver.planner import Planner  # noqa: E402
from quiver.prior import PriorChannel, evidence_share  # noqa: E402
from quiver.retrieval.hybrid import HybridRetriever  # noqa: E402

edges = [0.0, 1e-9, 0.2, 0.4, 0.6, 0.8, 1.0001]
B = defaultdict(lambda: [0, 0, 0, 0, 0])  # n, main any, prior any, main complete, prior complete
for task, limit, off in DEV:
    recs, qs = load(WT.parent / "quiver/.cache/toolret", task, limit, 7, off)
    cat = Catalog()
    for r in recs:
        cat.add(r)
    by_q = {r.qualified: r.source_id for r in recs}
    h = HybridRetriever()
    h.build(recs)
    pl = Planner(cat, h)
    pr = PriorChannel(cat)
    for q, need in qs:
        s = evidence_share(h.bm25, q)
        b = next(i for i in range(len(edges) - 1) if edges[i] <= s < edges[i + 1])
        m = [by_q[p.tool] for p in pl.plan(q, max_tools=5)]
        p = [by_q[t] for t, _, _ in pr.rank(q, 5)]
        row = B[b]
        row[0] += 1
        row[1] += any(n in m for n in need)
        row[2] += any(n in p for n in need)
        row[3] += all(n in m for n in need)
        row[4] += all(n in p for n in need)
for b in sorted(B):
    n, ma, pa, mc, pc = B[b]
    print(f"share [{edges[b]:.2f},{edges[b+1]:.2f})  n={n:4d}  any@5 main {ma/n:5.1%} prior {pa/n:5.1%}   "
          f"complete@5 main {mc/n:5.1%} prior {pc/n:5.1%}")
