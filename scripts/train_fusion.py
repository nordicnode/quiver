"""Fit the planner's learned fusion weights (HANDOFF item 1, evals/PREREG-fusion.md).

For every training request (ToolRet dev sets plus demo heldout/tuned, keyword-only), run the
planner's ``_candidates`` and ``features`` for the whole task and each decomposed step exactly
as ``Planner._plan_main`` does at inference, label each candidate 1 if it is a needed tool
else 0, and fit an L2-regularised logistic regression in numpy (Newton/IRLS, bias included).
Writes ``src/quiver/data/fusion.json`` with a ``weights`` object keyed bias + the planner's
FEATURES names, plus metadata. Deterministic and re-runnable.

    python scripts/train_fusion.py [--data .cache/toolret] [--l2 1.0] [--out src/quiver/data/fusion.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]

from quiver.catalog import Catalog
from quiver.planner import Planner, decompose
from quiver.retrieval.hybrid import HybridRetriever

TOOLRET_DEV = [("restgpt-tmdb", 300, 0), ("restgpt-spotify", 300, 0), ("taskbench-daily", 300, 0),
               ("ultratool", 200, 0), ("apigen", 200, 0)]
DEMO_DEV = ("heldout", "tuned")


def make_planner(records):
    """Keyword-only planner with the default planner settings, as the dev evals run it."""
    cat = Catalog()
    for r in records:
        cat.add(r)
    retr = HybridRetriever()
    retr.build(records)
    pl = Planner(cat, retr, None)
    pl.grounding = "regex"
    pl.fusion = "rrf"
    return pl


def request_rows(planner: Planner, task: str, needed: set[str]) -> list[tuple[str, dict[str, float], int]]:
    """Every candidate the planner scores for one request: whole task and each step.

    Mirrors ``Planner._plan_main``'s decomposition, per-step app inheritance and literals.
    Returns ``(tool_key, feature_dict, label)`` rows with label 1 iff the tool is needed.
    """
    intents = decompose(task, actions=planner.actions() if (planner.use_signals and planner.merge_steps) else None)
    entities = planner.literals(task)
    task_aff = planner.vocab().affinity(task) if planner.use_signals else {}
    own = [planner.vocab().affinity(i) if planner.use_signals else {} for i in intents]
    claimed = set().union(*own) if own else set()
    rows: list[tuple[str, dict[str, float], int]] = []

    def add(text: str, affinity: dict[str, int], ents) -> str | None:
        base, info = planner._candidates(text, affinity, ents)
        if info is None:
            return None
        for key, values in planner.features(text, info).items():
            rows.append((key, dict(zip(planner.FEATURES, values, strict=True)), int(key in needed)))
        return base[0][0] if base else None

    prev_server = None
    for intent, mine in zip(intents, own, strict=True):
        inherit = {} if (not mine and claimed and len(intents) > 1) else task_aff
        if planner.use_signals and planner.carry_app and not mine and not claimed and prev_server:
            inherit = {prev_server: 1}
        top = add(intent, inherit, planner.literals(intent))
        if top and (r0 := planner.catalog.get(top)):
            prev_server = r0.server
    add(task, task_aff, entities)
    return rows


def load_toolret_sets(data: Path):
    from toolret_eval import load

    out = []
    for task, limit, offset in TOOLRET_DEV:
        recs, queries = load(data, task, limit, 7, offset)
        to_q = {r.source_id: r.qualified for r in recs}  # type: ignore[attr-defined]
        out.append((task, recs, [(q, {to_q[i] for i in ids if i in to_q}) for q, ids in queries]))
    return out


def load_demo_sets():
    from quiver import evals

    records = evals.demo_records_expanded(True)
    out = []
    for name, tasks in (("demo-heldout", evals.HELDOUT), ("demo-tuned", evals.TASKS)):
        out.append((name, records, [(task, set(need)) for task, need in tasks]))
    return out


def fit_logistic(X, y, l2: float):
    """L2-regularised logistic regression by Newton's method; bias unpenalised, returned first."""
    import numpy as np

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    A = np.column_stack([np.ones(n), X])
    w = np.zeros(d + 1)
    pen = np.full(d + 1, float(l2))
    pen[0] = 0.0
    for _ in range(100):
        z = A @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))
        grad = A.T @ (p - y) + pen * w
        hess = (A * (p * (1.0 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / ".cache" / "toolret"))
    ap.add_argument("--out", default=str(ROOT / "src" / "quiver" / "data" / "fusion.json"))
    ap.add_argument("--l2", type=float, default=1.0)
    a = ap.parse_args()
    import numpy as np

    rows: list[list[float]] = []
    labels: list[int] = []
    meta: dict[str, dict[str, int]] = {}
    for name, records, queries in load_toolret_sets(Path(a.data)) + load_demo_sets():
        pl = make_planner(records)
        n_rows = n_pos = 0
        for task, needed in queries:
            for _key, feats, label in request_rows(pl, task, needed):
                rows.append([feats[f] for f in Planner.FEATURES])
                labels.append(label)
                n_rows += 1
                n_pos += label
        meta[name] = {"requests": len(queries), "rows": n_rows, "positives": n_pos}
        print(f"  {name:20} {len(queries):4d} requests, {n_rows:6d} candidates, {n_pos:4d} positives", flush=True)
    X = np.asarray(rows, dtype=float)
    y = np.asarray(labels, dtype=float)
    w = fit_logistic(X, y, a.l2)
    weights = {"bias": float(w[0]), **{n: float(v) for n, v in zip(Planner.FEATURES, w[1:], strict=True)}}
    out = {
        "weights": weights,
        "features": list(Planner.FEATURES),
        "l2": a.l2,
        "rows": len(rows),
        "positives": int(y.sum()),
        "sets": meta,
        "model": "L2-regularised logistic regression (numpy, Newton/IRLS, bias included)",
        "source": "ToolRet dev sets (seed 7) + demo heldout/tuned, keyword-only",
    }
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"  {len(rows)} rows, {int(y.sum())} positives, l2={a.l2}")
    print("weights:", {k: round(v, 4) for k, v in weights.items()})


if __name__ == "__main__":
    main()
