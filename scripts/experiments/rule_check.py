"""Apply the default decision rule (evals/PREREG-decision-rule.md) to rule_eval.py outputs.

    python scripts/experiments/rule_check.py evals/decision-rule

Reads outside-keyword.json, outside-hybrid.json, demo-keyword.json, demo-hybrid.json in the
directory and prints, per condition against baseline: the outside sum, every set's drop at
@5/@10, the hybrid subset, and the pooled demo blind guard (blind1-5) with its task classes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CONDS = ("fusion", "split", "named_cap", "all3")
CLEAN = ("craft-math-algebra", "craft-tabmwp", "craft-vqa", "gorilla-huggingface", "gorilla-pytorch",
         "gorilla-tensor", "mnms", "taskbench-huggingface", "taskbench-multimedia", "toolink")
NO_HYBRID = ("toolbench", "toolace")


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def outside_table(data: dict, cond: str, dense_label: str) -> dict:
    sets = [k for k in data if not k.startswith("_")]
    base = {k: data[k]["baseline"] for k in sets if "baseline" in data[k]}
    res = {"sum_base": 0.0, "sum_cond": 0.0, "drops": [], "missing": []}
    for s in sets:
        if cond not in data[s] or "baseline" not in data[s]:
            res["missing"].append(s)
            continue
        c = data[s][cond]
        b = base[s]
        res["sum_base"] += b["c5"] + b["c10"]
        res["sum_cond"] += c["c5"] + c["c10"]
        for k in ("c5", "c10"):
            d = round(c[k] - b[k], 2)
            if d < -1.0:
                res["drops"].append((s, k, b[k], c[k], d))
    print(f"\n== outside ({dense_label}): {len(sets) - len(res['missing'])} sets ==")
    print(f"  sum of complete@5 + complete@10: main {res['sum_base']:.2f} -> {cond} {res['sum_cond']:.2f} "
          f"({res['sum_cond'] - res['sum_base']:+.2f})")
    print(f"  (a) sum improves: {res['sum_cond'] > res['sum_base']}")
    if res["drops"]:
        print(f"  (b) FAIL: {len(res['drops'])} set/k drops more than 1.0:")
        for s, k, b, c, d in res["drops"]:
            print(f"      {s:24} {k}: {b:.2f} -> {c:.2f} ({d:+.2f})")
    else:
        print("  (b) no single set drops more than 1.0: True")
    if res["missing"]:
        print(f"  missing: {res['missing']}")
    return res


def outside_rows(data: dict, cond: str) -> None:
    for s in sorted(k for k in data if not k.startswith("_")):
        if cond not in data[s] or "baseline" not in data[s]:
            continue
        b, c = data[s]["baseline"], data[s][cond]
        print(f"    {s:30} n={b['n']:4}  @5 {b['c5']:5.1f} -> {c['c5']:5.1f} ({c['c5'] - b['c5']:+5.1f})   "
              f"@10 {b['c10']:5.1f} -> {c['c10']:5.1f} ({c['c10'] - b['c10']:+5.1f})")


def demo_guard(data: dict, cond: str, tasks: dict[str, list[tuple[str, list[str]]]]) -> dict:
    pool_keys = ["demo-blind", "demo-blind2", "demo-blind3", "demo-blind4", "demo-blind5"]
    out: dict = {}
    base_ok5 = base_ok8 = cond_ok5 = cond_ok8 = 0
    total = 0
    cls = {b: [0, 0, 0, 0] for b in ("1", "2", "3", "4")}  # n, base@5, cond@5 ... per class
    cls = {b: {"n": 0, "b5": 0, "c5": 0, "b8": 0, "c8": 0} for b in ("1", "2", "3", "4")}
    for key in pool_keys:
        if key not in data or cond not in data[key] or "baseline" not in data[key]:
            continue
        b, c = data[key]["baseline"], data[key][cond]
        name = key[5:]
        need_lens = [len(n) for _, n in tasks[name]]
        for i, nl in enumerate(need_lens):
            total += 1
            b5, b8 = bool(b["q5"][i]), bool(b["q8"][i])
            c5, c8 = bool(c["q5"][i]), bool(c["q8"][i])
            base_ok5 += b5
            base_ok8 += b8
            cond_ok5 += c5
            cond_ok8 += c8
            bucket = str(min(nl, 4))
            if bucket in cls:
                cls[bucket]["n"] += 1
                cls[bucket]["b5"] += b5
                cls[bucket]["c5"] += c5
                cls[bucket]["b8"] += b8
                cls[bucket]["c8"] += c8
    p_b5, p_c5 = 100 * base_ok5 / total, 100 * cond_ok5 / total
    p_b8, p_c8 = 100 * base_ok8 / total, 100 * cond_ok8 / total
    print(f"\n== demo guard (pooled blind1-5, n={total}) ==")
    print(f"  pooled complete@5  main {p_b5:.2f} -> {cond} {p_c5:.2f} ({p_c5 - p_b5:+.2f})   "
          f"complete@8  main {p_b8:.2f} -> {cond} {p_c8:.2f} ({p_c8 - p_b8:+.2f})")
    block = p_c5 < p_b5 - 3.0 or p_c8 < p_b8 - 3.0
    print(f"  (c) pooled drop > 3.0 points at k=5 or k=8: {block}")
    collapsed = []
    for b, v in cls.items():
        if v["n"] == 0:
            continue
        d5 = 100 * v["c5"] / v["n"] - 100 * v["b5"] / v["n"]
        d8 = 100 * v["c8"] / v["n"] - 100 * v["b8"] / v["n"]
        flag = d5 < -10.0 or d8 < -10.0
        if flag:
            collapsed.append(b)
        print(f"    class {b} (n={v['n']:2}): @5 {100 * v['b5'] / v['n']:5.1f} -> "
              f"{100 * v['c5'] / v['n']:5.1f} ({d5:+5.1f})   @8 {100 * v['b8'] / v['n']:5.1f} -> "
              f"{100 * v['c8'] / v['n']:5.1f} ({d8:+5.1f}){'  COLLAPSE' if flag else ''}")
    print(f"  (d) class collapse: {bool(collapsed)} {collapsed}")
    out["block"] = block or bool(collapsed)
    return out


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "evals/decision-rule")
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")]
    from quiver.evals import HELDOUT, TASKS
    from quiver.evals_blind import BLIND
    from quiver.evals_blind2 import BLIND2
    from quiver.evals_blind3 import BLIND3
    from quiver.evals_blind4 import BLIND4
    from quiver.evals_blind5 import BLIND5

    tasks = {"heldout": HELDOUT, "tuned": TASKS, "blind": BLIND, "blind2": BLIND2, "blind3": BLIND3,
             "blind4": BLIND4, "blind5": BLIND5}
    kw = load(root / "outside-keyword.json")
    hy = load(root / "outside-hybrid.json")
    dkw = load(root / "demo-keyword.json")
    dhy = load(root / "demo-hybrid.json")
    verdicts = {}
    for cond in CONDS:
        print(f"\n########## {cond} vs baseline (main) ##########")
        ok = True
        if kw:
            r = outside_table(kw, cond, "keyword")
            outside_rows(kw, cond)
            clean_b = sum(kw[s]["baseline"]["c5"] + kw[s]["baseline"]["c10"] for s in kw
                          if not s.startswith("_") and (s[6:] in CLEAN or s == "fresh-toolbench@400"))
            clean_c = sum(kw[s][cond]["c5"] + kw[s][cond]["c10"] for s in kw
                          if not s.startswith("_") and (s[6:] in CLEAN or s == "fresh-toolbench@400"))
            print(f"  clean subset (10 never-fitted sets + ToolBench 400-1099): {clean_b:.2f} -> {clean_c:.2f} "
                  f"({clean_c - clean_b:+.2f})")
            ok = ok and r["sum_cond"] > r["sum_base"] and not r["drops"]
        if hy:
            r = outside_table(hy, cond, "hybrid")
            ok = ok and r["sum_cond"] > r["sum_base"] and not r["drops"]
        if dkw:
            g = demo_guard(dkw, cond, tasks)
            ok = ok and not g["block"]
        if dhy:
            g = demo_guard(dhy, cond, tasks)
            ok = ok and not g["block"]
        verdicts[cond] = ok
        print(f"  -> {cond}: {'PASS' if ok else 'FAIL'}")
    print("\n===== verdicts (keyword + hybrid + demo guard) =====")
    for cond, ok in verdicts.items():
        print(f"  {cond:10} {'PASS -> flip to default' if ok else 'FAIL -> stays opt-in'}")


if __name__ == "__main__":
    main()
