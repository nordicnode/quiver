"""Usage lane on ToolBench: cache main's plans, then tune the lane by cross-validation inside
the logs only (see evals/PREREG-usage-lane.md).

    python scripts/experiments/usage_lane_cv.py prep   # main's plans for logs + test (slow, once)
    python scripts/experiments/usage_lane_cv.py cv     # 5-fold CV inside the logs (fast)
    python scripts/experiments/usage_lane_cv.py test --neighbours 10 --feature max   # blind, once

Logs = ToolBench rows 400-1099 (seed-7 order), test = rows 0-399. Keyword mode, CPU only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WT / "src"), str(WT / "scripts")]

import pyarrow.parquet as pq
from toolret_eval import load, score

from quiver.catalog import Catalog
from quiver.planner import Planner
from quiver.retrieval.bm25 import BM25Index
from quiver.retrieval.hybrid import HybridRetriever
from quiver.usage_lane import UsageLane

DATA = WT / ".cache/toolret"
OUT = WT / "evals/usage-lane"
CACHE = OUT / "toolbench_main_plans.json"
KS = (5, 10)


def log_rows(lo: int = 400, hi: int = 1100) -> list[tuple[str, list[str]]]:
    rows = pq.read_table(DATA / "q_toolbench.parquet").to_pylist()
    random.Random(7).shuffle(rows)
    return [(r["query"], [lab["id"] for lab in json.loads(r["labels"])]) for r in rows[lo:hi]]


def prep() -> None:
    recs, test = load(DATA, "toolbench", 400, 7, 0)
    logs = log_rows()
    cat = Catalog()
    for r in recs:
        cat.add(r)
    by_q = {r.qualified: r.source_id for r in recs}  # type: ignore[attr-defined]
    kw = HybridRetriever()
    kw.build(recs)
    planner = Planner(cat, kw)
    bm = BM25Index()
    bm.build(recs)
    print(f"{len(recs)} tools, {len(test)} test, {len(logs)} logs", flush=True)
    part = OUT / "prep.partial.json"
    out: dict = json.loads(part.read_text()) if part.exists() else {"tools": len(recs), "test": [], "logs": []}
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, qs in (("test", test), ("logs", logs)):
        for i, (q, need) in enumerate(qs):
            if i < len(out[name]):
                continue  # resumed
            row = {"q": q, "need": need,
                   "bm25": [by_q[x] for x, _ in bm.search(q, 10, expand=False)]}
            for k in KS:
                row[f"main@{k}"] = [by_q[p.tool] for p in planner.plan(q, max_tools=k)]
            out[name].append(row)
            if i % 25 == 0:
                part.write_text(json.dumps(out))
                print(f"  {name} {i} ({time.time() - t0:.0f}s)", flush=True)
    out["corpus"] = sorted(by_q.values())
    CACHE.write_text(json.dumps(out))
    part.unlink(missing_ok=True)
    print(f"wrote {CACHE} in {time.time() - t0:.0f}s")


def fused_rankings(lane: UsageLane, rows: list[dict], corpus: set[str], k: int) -> list[list[str]]:
    out = []
    for row in rows:
        ev = {t: p for t, p in lane.evidence(row["q"]).items() if t in corpus}
        out.append([t for t, _f, _p in lane.fuse(row[f"main@{k}"], ev, k, lambda t: t in corpus)])
    return out


def fit_lane(train: list[dict], corpus: set[str], neighbours: int, feature: str, fusion: str = "prp") -> UsageLane:
    lane = UsageLane(neighbours=neighbours, feature=feature, fusion=fusion).fit([(r["q"], r["need"]) for r in train])
    inside = [r for r in train if all(t in corpus for t in r["need"])]
    for k in KS:
        lane.set_main_precision(k, [r[f"main@{k}"] for r in inside], [r["need"] for r in inside])
    return lane


def complete(rankings: list[list[str]], rows: list[dict], k: int) -> float:
    if not rows:
        return float("nan")
    return 100.0 * sum(score(rk[:k], r["need"])[0] for rk, r in zip(rankings, rows, strict=True)) / len(rows)


def cv() -> None:
    data = json.loads(CACHE.read_text())
    corpus = set(data["corpus"])
    logs = data["logs"]
    order = list(range(len(logs)))
    random.Random(11).shuffle(order)
    folds = [order[i::5] for i in range(5)]
    print("5-fold CV inside the logs (held-out fold restricted to requests whose tools are in the corpus)")
    print("variant                  main C@5/C@10   lane C@5/C@10   sum gain")
    variants = [(m, f, "prp") for m in (5, 10, 20) for f in ("max", "noisy-or", "vote")]
    variants += [(m, f, s) for m in (5, 10, 20) for f in ("max", "noisy-or", "vote") for s in ("slots-1", "slots-2")]
    for neighbours, feature, fusion in variants:
        if True:
            tot = {"main5": 0, "main10": 0, "lane5": 0, "lane10": 0, "n": 0}
            for f in range(5):
                held = set(folds[f])
                train = [logs[i] for i in order if i not in held]
                test = [logs[i] for i in folds[f] if all(t in corpus for t in logs[i]["need"])]
                lane = fit_lane(train, corpus, neighbours, feature, fusion)
                for k in KS:
                    fr = fused_rankings(lane, test, corpus, k)
                    tot[f"lane{k}"] += sum(score(x[:k], r["need"])[0] for x, r in zip(fr, test, strict=True))
                    tot[f"main{k}"] += sum(score(r[f"main@{k}"][:k], r["need"])[0] for r in test)
                tot["n"] += len(test)
            n = tot["n"]
            m5, m10, l5, l10 = (100 * tot[x] / n for x in ("main5", "main10", "lane5", "lane10"))
            print(f"  m={neighbours:<3} {feature:9} {fusion:8} {m5:5.1f} / {m10:5.1f}   {l5:5.1f} / {l10:5.1f}   "
                  f"{l5 + l10 - m5 - m10:+5.1f}   (n={n})", flush=True)


def test(neighbours: int, feature: str, fusion: str) -> None:
    data = json.loads(CACHE.read_text())
    corpus = set(data["corpus"])
    lane = fit_lane(data["logs"], corpus, neighbours, feature, fusion)
    seen = {t for r in data["logs"] for t in r["need"]}
    rows = data["test"]
    groups = {"all": rows, "seen (every tool in logs)": [r for r in rows if all(t in seen for t in r["need"])],
              "unseen (some tool never logged)": [r for r in rows if not all(t in seen for t in r["need"])]}
    print(f"lane m={neighbours} feature={feature} fusion={fusion}; main precision @5 "
          f"{[round(x, 3) for x in lane.main_precision(5)]}")
    fused = {k: fused_rankings(lane, rows, corpus, k) for k in KS}
    pos = {id(r): i for i, r in enumerate(rows)}
    for name, grp in groups.items():
        print(f"\n{name}: {len(grp)} requests")
        for label, get in (("BM25", lambda r, k: r["bm25"]), ("main (keyword planner)", lambda r, k: r[f"main@{k}"]),
                           ("main + usage lane", lambda r, k: fused[k][pos[id(r)]])):
            cells = []
            for k in KS:
                c = sum(score(get(r, k)[:k], r["need"])[0] for r in grp)
                rc = sum(score(get(r, k)[:k], r["need"])[1] for r in grp)
                cells.append(f"@{k} complete {100 * c / len(grp):5.1f} recall {100 * rc / len(grp):5.1f}")
            print(f"  {label:24} " + "   ".join(cells))
    changed = sum(fused[k][pos[id(r)]] != r[f"main@{k}"][:k] for r in rows for k in KS)
    print(f"\nrankings changed by the lane: {changed} of {2 * len(rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "cv", "test"])
    ap.add_argument("--neighbours", type=int, default=10)
    ap.add_argument("--feature", default="max")
    ap.add_argument("--fusion", default="prp")
    a = ap.parse_args()
    {"prep": prep, "cv": cv, "test": lambda: test(a.neighbours, a.feature, a.fusion)}[a.mode]()
