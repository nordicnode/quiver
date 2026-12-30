"""Decision-rule evaluation harness (evals/PREREG-decision-rule.md).

Measures the default-rule conditions through **Gateway.find**, which runs ``planner.plan``
and then ``Gateway.cap_per_server``. Learned fusion and request splitting act inside the
planner; the named-server cap acts in the gateway. Running every condition through the one
path exercises all three features on the same sets, against main's defaults.

Conditions (main's defaults are the baseline):

  baseline   QUIVER_FUSION=rrf, QUIVER_SPLIT=0, named_server_cap=False
  fusion     QUIVER_FUSION=learned
  split      QUIVER_SPLIT=1
  named_cap  settings.named_server_cap=True
  all3       all three on

Sets (``--sets``):

  demo     demo fleet through the gateway: heldout, tuned (dev, sanity only) and blind,
           blind2, blind3, blind4, blind5; k = 3/5/8. Packaged example requests on.
  outside  ToolBench requests 400-1099 (seed 7 order, the usage-lane log slice, never used
           as a test slice) and every ToolRet test set never evaluated before; k = 5/10;
           empty usage store (the usage lane is inactive).
  old      old slices with recorded numbers, for the parity check: ToolBench 0-199 and
           200-399 (planner-only numbers in evals/real-fixes/main.json) and the demo sets
           (gateway numbers in evals/named-server-cap/main.json).

Usage:

  python scripts/experiments/rule_eval.py --sets outside --label outside-keyword \\
      --out evals/decision-rule/outside-keyword.json
  python scripts/experiments/rule_eval.py --sets outside --label outside-hybrid \\
      --dense snowflake/snowflake-arctic-embed-m --out evals/decision-rule/outside-hybrid.json
  python scripts/experiments/rule_eval.py --sets demo --label demo-keyword --out ...

Each condition gets a fresh gateway. Results accumulate in the output JSON, one entry per
(set, condition, k), so an interrupted run resumes and repeated runs merge.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WT / "src"), str(WT / "scripts")]

from quiver.catalog import ToolRecord
from quiver.config import Config, Settings
from quiver.gateway import Gateway
from quiver.usage import UsageStore

CONDITIONS = ("baseline", "fusion", "split", "named_cap", "all3")
HYBRID_EXCLUDED = ("toolbench", "toolace")  # catalogs over MAX_DENSE_TOOLS: keyword decides
MAX_DENSE_TOOLS = 4000
KS_OUTSIDE = (5, 10)
KS_DEMO = (3, 5, 8)
MAX_TOOLS = 10
HARNESS = "unknown"

# ToolBench requests 400-1099 (seed-7 order) plus every ToolRet test set never evaluated
# before (the repo's evals, docs, STATUS and experiment JSONs name none of them).
FRESH_OUTSIDE: list[tuple[str, int, int]] = [
    ("toolbench", 700, 400),
    ("autotools-food", 200, 0),
    ("autotools-weather", 200, 0),
    ("craft-math-algebra", 200, 0),
    ("craft-tabmwp", 200, 0),
    ("craft-vqa", 200, 0),
    ("gorilla-huggingface", 200, 0),
    ("gorilla-pytorch", 200, 0),
    ("gorilla-tensor", 200, 0),
    ("gpt4tools", 200, 0),
    ("gta", 200, 0),
    ("metatool", 200, 0),
    ("mnms", 200, 0),
    ("rotbench", 200, 0),
    ("t-eval-dialog", 200, 0),
    ("taskbench-huggingface", 200, 0),
    ("taskbench-multimedia", 200, 0),
    ("tool-be-honest", 200, 0),
    ("toolace", 200, 0),
    ("toolalpaca", 200, 0),
    ("toolbench-sam", 200, 0),
    ("toolemu", 200, 0),
    ("tooleyes", 200, 0),
    ("toolink", 200, 0),
]

OLD_OUTSIDE: list[tuple[str, int, int]] = [
    ("toolbench", 200, 0),
    ("toolbench", 200, 200),
    ("toollens", 200, 0),
    ("reversechain", 200, 0),
    ("t-eval-step", 200, 0),
    ("autotools-music", 200, 0),
    ("apibank", 200, 0),
    ("appbench", 200, 0),
]

DEMO_SETS = ("heldout", "tuned", "blind", "blind2", "blind3", "blind4", "blind5")


def apply_condition(cond: str) -> bool:
    """Set the planner's environment knobs for ``cond``; return the named-cap setting."""
    os.environ["QUIVER_FUSION"] = "learned" if cond in ("fusion", "all3") else "rrf"
    os.environ["QUIVER_SPLIT"] = "1" if cond in ("split", "all3") else "0"
    return cond in ("named_cap", "all3")


def api_servers(recs: list[ToolRecord]) -> list[ToolRecord]:
    """ToolRet corpora as several servers: one per API, the tool name before its last
    underscore (ToolBench's tool names are ``<API>_<endpoint>``), else the tool itself."""
    out: list[ToolRecord] = []
    for r in recs:
        server = r.name.rsplit("_", 1)[0] if "_" in r.name else r.name
        nr = ToolRecord(server=server[:60], name=r.name, description=r.description,
                        input_schema=r.input_schema, annotations=r.annotations, title=r.title)
        nr.source_id = r.source_id  # type: ignore[attr-defined]
        out.append(nr)
    return out


def harness_commit() -> str:
    """The git commit of the worktree running the harness; stored with every cell so that
    cells from different harness versions are never mixed."""
    try:
        out = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=False)
    except OSError:
        return "unknown"
    return out.stdout.strip() or "unknown"


def tasks_hash(queries, corpus: str = "") -> str:
    """Hash of the task data a cell ran on: every (request, needed tools) pair plus the corpus ids."""
    h = hashlib.sha256()
    for q, need in queries:
        h.update(q.encode())
        h.update(b"\0")
        h.update("\0".join(need).encode())
        h.update(b"\0\0")
    if corpus:
        h.update(corpus.encode())
    return h.hexdigest()[:16]


def cell_status(data: dict, key: str, cond: str, harness: str, data_hash: str) -> str:
    """'missing' (no cell), 'ok' (same harness commit and same task data), or 'stale'."""
    cell = data.get(key, {}).get(cond)
    if not cell:
        return "missing"
    if cell.get("harness") != harness or cell.get("data") != data_hash:
        return "stale"
    return "ok"


def _bucket(n: int) -> str:
    return str(n) if n < 4 else "4+"


def _dense_kwargs(dense: str | None) -> dict:
    if not dense or dense == "none":
        return {"dense_backend": "none"}
    return {"dense_backend": "fastembed", "dense_model": dense}


def _summarise(results: dict[int, list[tuple[bool, float]]], queries) -> dict:
    out: dict = {"n": len(queries)}
    for k, res in results.items():
        out[f"c{k}"] = round(100 * sum(c for c, _ in res) / len(res), 2)
        out[f"r{k}"] = round(100 * sum(r for _, r in res) / len(res), 2)
        out[f"q{k}"] = [bool(c) for c, _ in res]
    by_need = {}
    for b in ("1", "2", "3", "4+"):
        idx = [i for i, (_, need) in enumerate(queries) if _bucket(len(need)) == b]
        if not idx:
            continue
        by_need[b] = {"n": len(idx), **{
            f"c{k}": round(100 * sum(results[k][i][0] for i in idx) / len(idx), 2) for k in results}}
    out["by_need"] = by_need
    return out


def outside_data(set_name: str, limit: int, offset: int, grouping: str,
                 dense: str | None = None):
    """The records, requests and data hash of one outside set, as the gateway will see them."""
    from toolret_eval import load  # pyarrow is a script dependency, not a package dependency

    recs, queries = load(Path(DATA), set_name, limit, 7, offset)
    dense_mode = bool(dense and dense != "none")
    if dense_mode and (set_name in HYBRID_EXCLUDED or len(recs) > MAX_DENSE_TOOLS):
        raise ValueError(f"{set_name} ({len(recs)} tools) is excluded from hybrid mode")
    if grouping == "api":
        recs = api_servers(recs)
    dh = tasks_hash(queries, "|".join(sorted(str(r.source_id) for r in recs)))
    return recs, queries, dh


async def run_outside(set_name: str, recs: list[ToolRecord], queries, cond: str, dense: str | None,
                      data_dir: Path, dh: str, ks=KS_OUTSIDE) -> dict:
    from toolret_eval import score

    dense_mode = bool(dense and dense != "none")
    by_q = {r.qualified: r.source_id for r in recs}
    cap = apply_condition(cond)
    cfg = Config()
    cfg.settings.data_dir = data_dir
    cfg.settings.pin_definitions = False
    cfg.settings.warm_start = 0
    cfg.settings.max_tools = MAX_TOOLS
    cfg.settings.named_server_cap = cap
    for key, val in _dense_kwargs(dense).items():
        setattr(cfg.settings, key, val)
    gw = Gateway(cfg, usage=UsageStore())
    gw.pool.all_tools = lambda: recs
    t0 = time.time()
    gw.rebuild()
    mode = gw.retriever.mode
    if dense_mode and mode != "hybrid":
        raise RuntimeError(f"hybrid requested but the gateway resolved {mode!r} for {set_name}")
    if not dense_mode and mode != "bm25":
        raise RuntimeError(f"keyword requested but the gateway resolved {mode!r} for {set_name}")
    results: dict[int, list[tuple[bool, float]]] = {k: [] for k in ks}
    empty = 0
    for q, need in queries:
        for k in ks:
            res = await gw.find(q, max_tools=k, load=False)
            got = [by_q.get(t["name"], "?") for t in res["tools"]]
            if k == ks[0] and not got:
                empty += 1
            results[k].append(score(got, need))
    out = _summarise(results, queries)
    out.update({"mode": mode, "tools": len(gw.catalog), "blocked": len(gw.blocked), "empty": empty,
                "tools_raw": len(recs), "seconds": round(time.time() - t0, 1),
                "harness": HARNESS, "data": dh})
    return out


async def run_demo(name: str, tasks, cond: str, dense: str | None, data_dir: Path, dh: str) -> dict:
    from toolret_eval import score

    from quiver.demo import demo_servers

    cap = apply_condition(cond)
    kw = dict(_dense_kwargs(dense))
    dense_mode = bool(dense and dense != "none")
    cfg = Config(servers=demo_servers(),
                 settings=Settings(data_dir=data_dir, warm_start=0, max_tools=8, **kw))
    cfg.settings.named_server_cap = cap
    cfg.settings.pin_definitions = False  # definitions pinned by an earlier run must not hold tools
    results: dict[int, list[tuple[bool, float]]] = {k: [] for k in KS_DEMO}
    mode = ""
    async with Gateway(cfg, usage=UsageStore()) as gw:
        mode = gw.retriever.mode
        if dense_mode and mode != "hybrid":
            raise RuntimeError(f"hybrid requested but the gateway resolved {mode!r} for demo {name}")
        if not dense_mode and mode != "bm25":
            raise RuntimeError(f"keyword requested but the gateway resolved {mode!r} for demo {name}")
        for task, need in tasks:
            for k in KS_DEMO:
                res = await gw.find(task, max_tools=k, load=False)
                got = [t["name"] for t in res["tools"]]
                results[k].append(score(got, need))
    out = _summarise(results, tasks)
    out.update({"mode": mode, "harness": HARNESS, "data": dh})
    return out


def demo_sets(dev_only: bool = False) -> dict[str, list[tuple[str, list[str]]]]:
    from quiver import evals
    from quiver.evals_blind import BLIND
    from quiver.evals_blind2 import BLIND2
    from quiver.evals_blind3 import BLIND3
    from quiver.evals_blind4 import BLIND4
    from quiver.evals_blind5 import BLIND5

    sets = {"heldout": evals.HELDOUT, "tuned": evals.TASKS, "blind": BLIND, "blind2": BLIND2,
            "blind3": BLIND3, "blind4": BLIND4, "blind5": BLIND5}
    return {k: v for k, v in sets.items() if k in (("heldout", "tuned") if dev_only else DEMO_SETS)}


async def main_async(args) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out_path.read_text()) if out_path.exists() else {}
    meta = data.setdefault("_meta", {"conditions": list(CONDITIONS), "dense": args.dense or "none",
                                     "grouping": args.grouping, "sets": args.sets})
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    conditions = [c for c in args.conditions.split(",") if c]
    only = set(filter(None, args.only.split(",")))
    for cond in conditions:
        print(f"[{args.label}] condition {cond}", flush=True)
        if args.sets in ("demo", "demodev"):
            exp = data_dir / "expansions.json"
            if not exp.exists():
                shutil.copy(WT / "src" / "quiver" / "data" / "demo_expansions.json", exp)
            for name, tasks in demo_sets(dev_only=args.sets == "demodev").items():
                if only and name not in only:
                    continue
                key = f"demo-{name}"
                dh = tasks_hash(tasks)
                status = cell_status(data, key, cond, HARNESS, dh)
                if status == "ok" and not args.force:
                    print(f"  {key:14} {cond:10} already done by this harness, skipping", flush=True)
                    continue
                if status == "stale" and not args.force:
                    old = data[key][cond]
                    raise SystemExit(
                        f"{key} {cond}: stored cell came from harness {old.get('harness')} on data "
                        f"{old.get('data')}; current harness {HARNESS}, data {dh}. Re-run with --force "
                        "to recompute it.")
                t0 = time.time()
                res = await run_demo(name, tasks, cond, args.dense, data_dir, dh)
                data.setdefault(key, {})[cond] = res
                print(f"  {key:14} {cond:10} " + " ".join(
                    f"@{k} {res[f'c{k}']:5.1f}" for k in KS_DEMO) + f"  ({time.time() - t0:.0f}s)", flush=True)
                out_path.write_text(json.dumps(data, indent=1))
        else:
            sets = OLD_OUTSIDE if args.sets == "old" else FRESH_OUTSIDE
            dense_mode = bool(args.dense and args.dense != "none")
            for set_name, limit, offset in sets:
                label = f"{set_name}@{offset}" if offset else set_name
                if only and label not in only and set_name not in only:
                    continue
                if dense_mode and args.sets == "outside" and set_name in HYBRID_EXCLUDED:
                    print(f"  {label:28} skipped in hybrid mode (catalog over {MAX_DENSE_TOOLS} tools)",
                          flush=True)
                    continue
                key = label if args.sets == "old" else f"fresh-{label}"
                recs, queries, dh = outside_data(set_name, limit, offset, args.grouping, args.dense)
                status = cell_status(data, key, cond, HARNESS, dh)
                if status == "ok" and not args.force:
                    print(f"  {key:28} {cond:10} already done by this harness, skipping", flush=True)
                    continue
                if status == "stale" and not args.force:
                    old = data[key][cond]
                    raise SystemExit(
                        f"{key} {cond}: stored cell came from harness {old.get('harness')} on data "
                        f"{old.get('data')}; current harness {HARNESS}, data {dh}. Re-run with --force "
                        "to recompute it.")
                t0 = time.time()
                res = await run_outside(set_name, recs, queries, cond, args.dense, data_dir, dh)
                data.setdefault(key, {})[cond] = res
                print(f"  {key:28} {cond:10} C@5 {res['c5']:5.1f} C@10 {res['c10']:5.1f} "
                      f"({res['tools']} tools, {time.time() - t0:.0f}s)", flush=True)
                out_path.write_text(json.dumps(data, indent=1))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["harness"] = HARNESS
    out_path.write_text(json.dumps(data, indent=1))
    print(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="outside", choices=["outside", "old", "demo", "demodev"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--dense", default="none", help="fastembed model name, or 'none' for keyword")
    ap.add_argument("--grouping", default="api", choices=["api", "as-loaded"])
    ap.add_argument("--only", default="", help="comma list of set names to restrict to")
    ap.add_argument("--force", action="store_true",
                    help="recompute cells stored by another harness commit or data; without it a stale "
                         "cell stops the run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default=str(WT.parent / "quiver" / ".cache" / "rule-eval" / "data"))
    ap.add_argument("--data", default=str(WT.parent / "quiver" / ".cache" / "toolret"))
    args = ap.parse_args()
    global DATA, HARNESS
    DATA = args.data
    HARNESS = harness_commit()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
