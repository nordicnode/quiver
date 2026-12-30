"""Apply the default decision rule (evals/PREREG-decision-rule.md) to rule_eval.py outputs.

    python scripts/experiments/rule_check.py evals/decision-rule

Requires all four artifacts (outside-keyword.json, outside-hybrid.json, demo-keyword.json,
demo-hybrid.json) with every pre-registered set, condition and mode present; an incomplete
or mismatched file fails loudly and produces no verdict. Then prints, per condition against
baseline: the outside sum, every set's drop at @5/@10, the hybrid subset, and the pooled demo
blind guard (blind1-5) with its task classes. Individual flip verdicts also require the
joint all-three condition to pass the outside test (pre-registration §1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CONDS = ("fusion", "split", "named_cap", "all3")
CLEAN = ("craft-math-algebra", "craft-tabmwp", "craft-vqa", "gorilla-huggingface", "gorilla-pytorch",
         "gorilla-tensor", "mnms", "taskbench-huggingface", "taskbench-multimedia", "toolink")
OUTSIDE_SETS = ("fresh-toolbench@400", "fresh-autotools-food", "fresh-autotools-weather",
                "fresh-craft-math-algebra", "fresh-craft-tabmwp", "fresh-craft-vqa",
                "fresh-gorilla-huggingface", "fresh-gorilla-pytorch", "fresh-gorilla-tensor",
                "fresh-gpt4tools", "fresh-gta", "fresh-metatool", "fresh-mnms", "fresh-rotbench",
                "fresh-t-eval-dialog", "fresh-taskbench-huggingface", "fresh-taskbench-multimedia",
                "fresh-tool-be-honest", "fresh-toolace", "fresh-toolalpaca", "fresh-toolbench-sam",
                "fresh-toolemu", "fresh-tooleyes", "fresh-toolink")
HYBRID_EXCLUDED = {"fresh-toolbench@400", "fresh-toolace"}
HYBRID_SETS = tuple(s for s in OUTSIDE_SETS if s not in HYBRID_EXCLUDED)
DEMO_GUARD = ("demo-blind", "demo-blind2", "demo-blind3", "demo-blind4", "demo-blind5")
DEMO_FILE_SETS = ("demo-heldout", "demo-tuned", *DEMO_GUARD)


class Incomplete(Exception):
    pass


def load_checked(path: Path, expected_sets: tuple[str, ...], mode: str, label: str) -> dict:
    if not path.exists():
        raise Incomplete(f"missing {path}")
    data = json.loads(path.read_text())
    for s in expected_sets:
        if s not in data:
            raise Incomplete(f"{label}: set {s} missing from {path.name}")
        for cond in ("baseline", *CONDS):
            cell = data[s].get(cond)
            if not cell:
                raise Incomplete(f"{label}: {s} has no {cond} result in {path.name}")
            m = cell.get("mode", "")
            ok = (m == "hybrid") if mode == "hybrid" else (m == "bm25")
            if not ok:
                raise Incomplete(f"{label}: {s} {cond} ran in mode {m!r}, expected {mode}")
    extra = [s for s in data if not s.startswith("_") and s not in expected_sets]
    if extra:
        raise Incomplete(f"{label}: unexpected sets in {path.name}: {extra}")
    return data


def outside_check(data: dict, cond: str, dense_label: str) -> dict:
    base_sum = cond_sum = 0.0
    drops = []
    sets = sorted(k for k in data if not k.startswith("_"))
    for s in sets:
        b, c = data[s]["baseline"], data[s][cond]
        base_sum += b["c5"] + b["c10"]
        cond_sum += c["c5"] + c["c10"]
        for k in ("c5", "c10"):
            d = round(c[k] - b[k], 2)
            if d < -1.0:
                drops.append((s, k, b[k], c[k], d))
    print(f"\n== outside ({dense_label}): {len(sets)} sets ==")
    print(f"  sum of complete@5 + complete@10: main {base_sum:.2f} -> {cond} {cond_sum:.2f} "
          f"({cond_sum - base_sum:+.2f})")
    print(f"  (a) sum improves: {cond_sum > base_sum}")
    if drops:
        print(f"  (b) FAIL: {len(drops)} set/k drops more than 1.0:")
        for s, k, b, c, d in drops:
            print(f"      {s:30} {k}: {b:.2f} -> {c:.2f} ({d:+.2f})")
    else:
        print("  (b) no single set drops more than 1.0: True")
    clean_base = sum(data[s]["baseline"]["c5"] + data[s]["baseline"]["c10"] for s in sets
                     if s[6:] in CLEAN or s == "fresh-toolbench@400")
    clean_cond = sum(data[s][cond]["c5"] + data[s][cond]["c10"] for s in sets
                     if s[6:] in CLEAN or s == "fresh-toolbench@400")
    print(f"  clean subset (10 never-fitted sets + ToolBench 400-1099): {clean_base:.2f} -> "
          f"{clean_cond:.2f} ({clean_cond - clean_base:+.2f})")
    return {"pass": cond_sum > base_sum and not drops, "sum_base": base_sum, "sum_cond": cond_sum}


def outside_rows(data: dict, cond: str) -> None:
    for s in sorted(k for k in data if not k.startswith("_")):
        b, c = data[s]["baseline"], data[s][cond]
        print(f"    {s:30} n={b['n']:4}  @5 {b['c5']:5.1f} -> {c['c5']:5.1f} ({c['c5'] - b['c5']:+5.1f})   "
              f"@10 {b['c10']:5.1f} -> {c['c10']:5.1f} ({c['c10'] - b['c10']:+5.1f})")


def demo_guard(data: dict, cond: str, tasks: dict[str, list[tuple[str, list[str]]]]) -> dict:
    total = 0
    ok = {"base5": 0, "base8": 0, "cond5": 0, "cond8": 0}
    cls = {b: {"n": 0, "b5": 0, "c5": 0, "b8": 0, "c8": 0} for b in ("1", "2", "3", "4")}
    for key in DEMO_GUARD:
        b, c = data[key]["baseline"], data[key][cond]
        tasks = tasks.get(key[5:])
        if tasks is None or len(tasks) != b["n"]:
            raise Incomplete(f"demo set {key} has no task list of length {b['n']}")
        if len(b["q5"]) != b["n"] or len(b["q8"]) != b["n"] or len(c["q5"]) != c["n"]:
            raise Incomplete(f"demo set {key} per-query results do not match n")
        for i, (_t, need) in enumerate(tasks):
            total += 1
            b5, b8 = bool(b["q5"][i]), bool(b["q8"][i])
            c5, c8 = bool(c["q5"][i]), bool(c["q8"][i])
            ok["base5"] += b5
            ok["base8"] += b8
            ok["cond5"] += c5
            ok["cond8"] += c8
            bucket = str(min(len(need), 4))
            if bucket in cls:
                cls[bucket]["n"] += 1
                cls[bucket]["b5"] += b5
                cls[bucket]["c5"] += c5
                cls[bucket]["b8"] += b8
                cls[bucket]["c8"] += c8
    p_b5, p_c5 = 100 * ok["base5"] / total, 100 * ok["cond5"] / total
    p_b8, p_c8 = 100 * ok["base8"] / total, 100 * ok["cond8"] / total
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
    return {"block": block or bool(collapsed)}


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "evals/decision-rule")
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")]
    from quiver import evals
    from quiver.evals_blind import BLIND
    from quiver.evals_blind2 import BLIND2
    from quiver.evals_blind3 import BLIND3
    from quiver.evals_blind4 import BLIND4
    from quiver.evals_blind5 import BLIND5

    tasks = {"heldout": evals.HELDOUT, "tuned": evals.TASKS, "blind": BLIND, "blind2": BLIND2,
             "blind3": BLIND3, "blind4": BLIND4, "blind5": BLIND5}
    try:
        kw = load_checked(root / "outside-keyword.json", OUTSIDE_SETS, "bm25", "keyword")
        hy = load_checked(root / "outside-hybrid.json", HYBRID_SETS, "hybrid", "hybrid")
        dkw = load_checked(root / "demo-keyword.json", DEMO_FILE_SETS, "bm25", "demo-keyword")
        dhy = load_checked(root / "demo-hybrid.json", DEMO_FILE_SETS, "hybrid", "demo-hybrid")
    except Incomplete as e:
        print(f"INCOMPLETE: {e}\nNo verdict: the pre-registered evidence is not all present.")
        raise SystemExit(2) from None

    out_pass: dict[str, bool] = {}
    for cond in CONDS:
        print(f"\n########## {cond} vs baseline (main) ##########")
        r = outside_check(kw, cond, "keyword")
        outside_rows(kw, cond)
        r_h = outside_check(hy, cond, "hybrid")
        g = demo_guard(dkw, cond, tasks)
        gh = demo_guard(dhy, cond, tasks)
        out_pass[cond] = r["pass"] and r_h["pass"]
        verdict = out_pass[cond] and not g["block"] and not gh["block"]
        print(f"  -> outside pass (keyword & hybrid): {out_pass[cond]}; "
              f"guard blocked: {g['block'] or gh['block']}")
        print(f"  -> {cond}: {'PASS' if verdict else 'FAIL'}")
        out_pass[cond] = verdict

    joint = out_pass["all3"]
    print("\n===== verdicts (outside keyword + hybrid, demo guard, joint all3 gate) =====")
    for cond in CONDS[:-1]:
        ok = out_pass[cond] and joint
        if out_pass[cond] and not joint:
            print(f"  {cond:10} GATED: passes alone but the joint all3 condition fails the outside test")
        else:
            print(f"  {cond:10} {'PASS -> flip to default' if ok else 'FAIL -> stays opt-in'}")
    print(f"  {'all3':10} {'PASS' if joint else 'FAIL'} (joint check)")


if __name__ == "__main__":
    main()
