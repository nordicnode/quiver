"""Measure the named-server cap through the gateway (Gateway.find), keyword-only.

Sets:
  demo dev: heldout, tuned; demo blind: blind, blind2, blind3, blind4; k = 3/5/8.
  real-server regression check: the 12 offline tasks (tests/data/real_servers_tools.json),
  k = 5/8. Regression check only, never tuned on.

Demo runs load the packaged example requests through the gateway's expansions cache (same
catalog as ``quiver eval``), use an empty usage store and dense off. Works on main and on a
branch: run with PYTHONPATH pointing at the version to measure, then compare. The named-server
cap is off by default; ``--named-server-cap`` turns it on (branch only).

  PYTHONPATH=/path/to/main/src python scripts/experiments/named_cap_eval.py run --label main --out main.json
  PYTHONPATH=src python scripts/experiments/named_cap_eval.py run --label branch-default
  PYTHONPATH=src python scripts/experiments/named_cap_eval.py run --label branch-flag-on --named-server-cap
  python scripts/experiments/named_cap_eval.py compare main.json branch-default.json
  python scripts/experiments/named_cap_eval.py compare main.json branch-flag-on.json
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import quiver
from quiver.config import Config, Settings
from quiver.demo import demo_servers
from quiver.gateway import Gateway
from quiver.text import tokenize
from quiver.usage import UsageStore

ROOT = Path(quiver.__file__).resolve().parents[2]
OUT_DIR = ROOT / "evals" / "named-server-cap"
DEMO_KS = (3, 5, 8)
REAL_KS = (5, 8)
DEMO_SETS = ("heldout", "tuned", "blind", "blind2", "blind3", "blind4")


def demo_sets() -> dict[str, list[tuple[str, list[str]]]]:
    from quiver import evals
    from quiver.evals_blind import BLIND
    from quiver.evals_blind2 import BLIND2
    from quiver.evals_blind3 import BLIND3
    from quiver.evals_blind4 import BLIND4

    return {"heldout": evals.HELDOUT, "tuned": evals.TASKS, "blind": BLIND, "blind2": BLIND2,
            "blind3": BLIND3, "blind4": BLIND4}


def real_tasks() -> list[tuple[str, list[list[str]]]]:
    spec = importlib.util.spec_from_file_location("rs_suite", ROOT / "evals" / "real-servers" / "suite.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TASKS


def _has_flag() -> bool:
    return hasattr(Settings(), "named_server_cap")


def affected(gw: Gateway, task: str, k: int) -> dict:
    """How the flag-on cap rule sees one task at budget k (empty when the flag is off)."""
    if not getattr(gw.config.settings, "named_server_cap", False) or not hasattr(gw.planner, "step_tops"):
        return {}
    from quiver.text import split_identifier

    servers = sorted(gw.catalog.servers())
    words = set(tokenize(task.lower()))
    named = sorted(s for s in servers if set(tokenize(s.lower())) & words)
    if not named:
        return {"named": [], "steps": {}, "caps": {}, "over": {}}
    words_old = set(tokenize(task))
    named_old = sorted(s for s in servers if set(tokenize(split_identifier(s))) & words_old)
    m = gw.config.settings.max_per_server
    m = max(1, -(-3 * k // 5)) if m is None else m
    steps: Counter[str] = Counter()
    for tool in gw.planner.step_tops(task):
        rec = gw.catalog.get(tool)
        if rec and rec.server in named:
            steps[rec.server] += 1
    caps = {s: max(m, steps.get(s, 0)) for s in named}
    per: Counter[str] = Counter()
    for p in gw.planner.plan(task, max_tools=k):
        rec = gw.catalog.get(p.tool)
        if rec:
            per[rec.server] += 1
    over = {s: per.get(s, 0) for s in named if per.get(s, 0) > caps[s]}
    return {"named": named, "named_old": named_old, "steps": dict(steps), "caps": caps, "over": over}


async def demo_run(expansions: bool, named_server_cap: bool) -> dict:
    out: dict = {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        if expansions:
            shutil.copy(ROOT / "src" / "quiver" / "data" / "demo_expansions.json", d / "expansions.json")
        kw = {"named_server_cap": True} if named_server_cap else {}
        cfg = Config(servers=demo_servers(), settings=Settings(data_dir=d, warm_start=0, max_tools=8, **kw))
        async with Gateway(cfg, usage=UsageStore()) as gw:
            out["_meta"] = {"quiver": quiver.__file__, "mode": gw.retriever.mode, "tools": len(gw.catalog),
                            "expansions": expansions,
                            "named_server_cap": getattr(gw.config.settings, "named_server_cap", False),
                            "servers": sorted(gw.catalog.servers())}
            for name, tasks in demo_sets().items():
                rows = []
                for task, need in tasks:
                    row: dict = {"task": task, "need": need, "loadouts": {}, "affected": {}}
                    for k in DEMO_KS:
                        res = await gw.find(task, max_tools=k, load=False)
                        row["loadouts"][str(k)] = [t["name"] for t in res["tools"]]
                        row["affected"][str(k)] = affected(gw, task, k)
                    rows.append(row)
                out[name] = rows
    return out


async def real_run(named_server_cap: bool) -> dict:
    from quiver.catalog import ToolRecord

    data = json.loads((ROOT / "tests" / "data" / "real_servers_tools.json").read_text())
    recs = [ToolRecord(server=x["server"], name=x["name"], description=x.get("description") or "",
                       input_schema=x.get("input_schema") or {"type": "object", "properties": {}},
                       annotations=x.get("annotations"), title=x.get("title")) for x in data]
    rows = []
    with tempfile.TemporaryDirectory() as td:
        cfg = Config()
        cfg.settings.data_dir = Path(td)
        cfg.settings.max_tools = 8
        if named_server_cap:
            cfg.settings.named_server_cap = True
        gw = Gateway(cfg, usage=UsageStore())
        gw.pool.all_tools = lambda: recs  # type: ignore[method-assign]
        gw.rebuild()
        for task, groups in real_tasks():
            row: dict = {"task": task, "groups": groups, "loadouts": {}, "affected": {}}
            for k in REAL_KS:
                res = await gw.find(task, max_tools=k, load=False, session="suite")
                row["loadouts"][str(k)] = [t["name"] for t in res["tools"]]
                row["affected"][str(k)] = affected(gw, task, k)
            rows.append(row)
    return {"_meta": {"quiver": quiver.__file__, "mode": gw.retriever.mode, "tools": len(gw.catalog),
                      "named_server_cap": getattr(cfg.settings, "named_server_cap", False),
                      "servers": sorted(gw.catalog.servers())}, "real": rows}


async def run(label: str, expansions: bool, named_server_cap: bool, dest: Path | None = None) -> Path:
    if named_server_cap and not _has_flag():
        raise SystemExit("this build has no settings.named_server_cap; run --named-server-cap on the branch")
    out = await demo_run(expansions, named_server_cap)
    real = await real_run(named_server_cap)
    out["real"] = real["real"]
    out["_meta"]["real"] = real["_meta"]
    dest = dest or (OUT_DIR / f"{label}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"wrote {dest}")
    return dest


def complete(loadout: list[str], need: list[str]) -> bool:
    got = set(loadout)
    return all(n in got for n in need)


def compare(a_path: Path, b_path: Path) -> None:
    a, b = json.loads(a_path.read_text()), json.loads(b_path.read_text())
    print(f"main: {a['_meta']['quiver']} ({a['_meta']['mode']}, expansions={a['_meta'].get('expansions')}, "
          f"named_server_cap={a['_meta'].get('named_server_cap', False)})")
    print(f"branch: {b['_meta']['quiver']} ({b['_meta']['mode']}, expansions={b['_meta'].get('expansions')}, "
          f"named_server_cap={b['_meta'].get('named_server_cap', False)})")
    same = total = 0
    for name in DEMO_SETS:
        for x, y in zip(a[name], b[name], strict=True):
            total += 1
            same += all(x["loadouts"][str(k)] == y["loadouts"][str(k)] for k in DEMO_KS)
    for x, y in zip(a["real"], b["real"], strict=True):
        total += 1
        same += all(x["loadouts"][str(k)] == y["loadouts"][str(k)] for k in REAL_KS)
    print(f"\nloadout parity (all tasks, every k): identical on {same}/{total} tasks")
    if same == total:
        print("  main and branch loadouts are identical at k=3/5/8 (demo) and k=5/8 (real)")
    print("\n=== demo sets: complete@3/@5/@8 (main -> branch, delta in tasks) ===")
    for name in DEMO_SETS:
        ra, rb = a[name], b[name]
        n = len(ra)
        cells = []
        for k in DEMO_KS:
            ks = str(k)
            ca = sum(complete(r["loadouts"][ks], r["need"]) for r in ra)
            cb = sum(complete(r["loadouts"][ks], r["need"]) for r in rb)
            cells.append(f"@{k} {ca}/{n} ({100 * ca / n:.1f}%) -> {cb}/{n} ({100 * cb / n:.1f}%) [{cb - ca:+d}]")
        print(f"  {name:8} n={n:2}  " + "  ".join(cells))
        for k in DEMO_KS:
            ks = str(k)
            for x, y in zip(ra, rb, strict=True):
                if x["loadouts"][ks] != y["loadouts"][ks]:
                    wa, wb = complete(x["loadouts"][ks], x["need"]), complete(y["loadouts"][ks], x["need"])
                    tag = "WIN " if wb and not wa else "LOSS" if wa and not wb else "same"
                    print(f"    @{k} {tag} {x['task']}")
                    print(f"      main:   {x['loadouts'][ks]}")
                    print(f"      branch: {y['loadouts'][ks]}")
    print("\n=== real-server regression (groups satisfied; n=12) ===")
    ra, rb = a["real"], b["real"]
    for k in REAL_KS:
        ks = str(k)
        ca = cb = ga = gb = 0
        for x, y in zip(ra, rb, strict=True):
            ha = [any(t in x["loadouts"][ks] for t in g) for g in x["groups"]]
            hb = [any(t in y["loadouts"][ks] for t in g) for g in x["groups"]]
            ca += all(ha)
            cb += all(hb)
            ga += sum(ha)
            gb += sum(hb)
            if x["loadouts"][ks] != y["loadouts"][ks]:
                print(f"  @{k} changed {x['task']}: main {x['loadouts'][ks]} | branch {y['loadouts'][ks]}")
        print(f"  @{k}: complete {ca}/12 -> {cb}/12, groups {ga}/24 -> {gb}/24")
    print("\n=== tasks the rule can touch (branch: server named in the task) ===")
    if not any(y["affected"].get("3") or y["affected"].get("5") or y["affected"].get("8")
               for name in DEMO_SETS for y in b[name]):
        print("  (affected counts are recorded only for a --named-server-cap run)")
    for k in DEMO_KS:
        ks = str(k)
        named = over = changed = total = 0
        for name in DEMO_SETS:
            for x, y in zip(a[name], b[name], strict=True):
                total += 1
                aff = y["affected"].get(ks) or {}
                if aff.get("named"):
                    named += 1
                if aff.get("over"):
                    over += 1
                if x["loadouts"][ks] != y["loadouts"][ks]:
                    changed += 1
        print(f"  demo @{k}: {named}/{total} tasks name a server; new cap trims picks on {over}; loadout differs on {changed}")
    for k in REAL_KS:
        ks = str(k)
        named = over = changed = total = 0
        for x, y in zip(ra, rb, strict=True):
            total += 1
            aff = y["affected"].get(ks) or {}
            if aff.get("named"):
                named += 1
            if aff.get("over"):
                over += 1
            if x["loadouts"][ks] != y["loadouts"][ks]:
                changed += 1
        print(f"  real @{k}: {named}/{total} tasks name a server; new cap trims picks on {over}; loadout differs on {changed}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--out", default="")
    r.add_argument("--no-expansions", action="store_true")
    r.add_argument("--named-server-cap", action="store_true", help="turn settings.named_server_cap on")
    c = sub.add_parser("compare")
    c.add_argument("main")
    c.add_argument("branch")
    a = ap.parse_args()
    if a.cmd == "run":
        asyncio.run(run(a.label, not a.no_expansions, a.named_server_cap, Path(a.out) if a.out else None))
    else:
        compare(Path(a.main), Path(a.branch))


if __name__ == "__main__":
    main()
