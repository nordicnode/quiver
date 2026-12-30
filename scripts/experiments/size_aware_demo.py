"""Synthetic demonstration of the size-aware decision rule (docs/DECISION-RULE.md).

    python scripts/experiments/size_aware_demo.py

Builds small synthetic outside-set tables (same shape as rule_eval.py output: per-request
q5/q10 booleans with c5/c10 derived) and prints the verdict of each scenario plus the
runtime for the real 24-set, 3,221-request shape at 10,000 resamples.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from size_aware import RESAMPLES, evaluate


def cell(q5: list[bool], q10: list[bool]) -> dict:
    return {"n": len(q5), "q5": q5, "q10": q10,
            "c5": round(100 * sum(q5) / len(q5), 2), "c10": round(100 * sum(q10) / len(q10), 2)}


def make_set(n: int, base_ok: int, lost5: int, lost10: int, gained: int = 0) -> dict:
    """Baseline: first base_ok requests succeed at both k. Variant: ``lost5``/``lost10`` of
    those fail at k=5/k=10, and ``gained`` of the baseline failures start succeeding."""
    b5 = [i < base_ok for i in range(n)]
    b10 = [i < base_ok for i in range(n)]
    v5, v10 = list(b5), list(b10)
    lost5_idx = [i for i in range(base_ok)][:lost5]
    lost10_idx = [i for i in range(base_ok)][:lost10]
    for i in lost5_idx:
        v5[i] = False
    for i in lost10_idx:
        v10[i] = False
    for j in range(gained):
        i = base_ok + j
        if i < n:
            v5[i] = True
            v10[i] = True
    return {"baseline": cell(b5, b10), "variant": cell(v5, v10)}


def show(name: str, verdict: dict) -> None:
    worst = sorted(verdict["sets"], key=lambda v: v.hi_block["5"])[:3]
    print(f"\n{name}")
    print(f"  pooled diff {verdict['pooled_diff']:+.2f} pp, 95% [{verdict['pooled_lo']:+.2f}, "
          f"{verdict['pooled_hi']:+.2f}]  ->  pooled pass: {verdict['pooled_pass']}")
    print(f"  blocked sets: {verdict['blocked_sets'] or 'none'}")
    for v in worst:
        print(f"    {v.name:26} n={v.n:4} @5 {v.diff['5']:+6.2f} upper {v.hi_block['5']:+6.2f} "
              f"@10 {v.diff['10']:+6.2f} upper {v.hi_block['10']:+6.2f}")
    print(f"  RULE VERDICT: {'PASS' if verdict['pass'] else 'FAIL'}")


def main() -> None:
    print(f"size-aware rule demo: B={RESAMPLES} paired bootstrap resamples, fixed seed")

    show("1. large set, tiny noisy drop (n=2000, -0.5 pp: 10 requests lost) -> no block",
         evaluate({"big": make_set(2000, 1200, 10, 10)}, "variant"))
    show("2. small set, same -7.1 pp drop (n=14, 1 request lost) -> no block (too noisy)",
         evaluate({"small": make_set(14, 10, 1, 1)}, "variant"))
    show("3. small set, real large drop (n=14, 8 of 14 requests lost) -> block",
         evaluate({"small": make_set(14, 14, 8, 8)}, "variant"))
    show("4. pooled improves, one set truly worse (n=300, 30% lost) -> block",
         evaluate({**{f"win{i}": make_set(300, 150, 0, 0, gained=30) for i in range(5)},
                   "worse": make_set(300, 200, 90, 90)}, "variant"))
    show("5. exact tie (identical arms) -> no block, pooled lower bound 0 fails",
         evaluate({"tie": make_set(400, 300, 0, 0)}, "variant"))
    show("6. one set unchanged with zero variance, one improves slightly -> pass",
         evaluate({"tie": make_set(400, 300, 0, 0),
                   "gain": make_set(400, 100, 0, 0, gained=20)}, "variant"))

    # Sizes of the 24 fresh outside sets (evals/PREREG-decision-rule.md §2): 3,221 requests.
    sizes = [700, 22, 11, 200, 174, 200, 200, 43, 55, 32, 14, 200, 33, 200, 50, 23, 40, 200,
             200, 94, 197, 38, 95, 200]
    assert len(sizes) == 24 and sum(sizes) == 3221
    data = {f"s{i}": make_set(n, n // 2, 1, 2) for i, n in enumerate(sizes)}
    t0 = time.time()
    evaluate(data, "variant")
    dt = time.time() - t0
    print(f"\nRuntime: 24 sets / {sum(sizes)} requests / 2 k / {RESAMPLES} resamples: {dt:.2f} s "
          f"(one condition vs baseline, single CPU core).")


if __name__ == "__main__":
    main()
