from pathlib import Path as _P
import os as _os
QROOT = _P(_os.environ.get("QUIVER_ROOT", _P(__file__).resolve().parents[2]))
"""Aggregate results/<model>/*.json into markdown tables (printed; pasted into REPORT.md)."""
import json, glob, os, subprocess
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent / os.environ.get("EVAL_RESULTS", "results")
ORDER = ["arctic-m", "bge-small", "nomic-v1.5-Q", "qwen3-0.6b-Q", "qwen3-0.6b", "opentoolsearch-0.6b",
         "tool-embed-0.6b", "tool-embed-0.6b-toolinst"]
TR = ["restgpt-tmdb", "restgpt-spotify", "taskbench-daily", "ultratool", "toolbench-1k"]
SIZE = {  # on-disk paths of the weights actually loaded
    "arctic-m": str(QROOT / ".cache" / "fe/models--Snowflake--snowflake-arctic-embed-m"),
    "bge-small": str(QROOT / ".cache" / "fe/models--Qdrant--bge-small-en-v1.5-onnx-Q"),
    "nomic-v1.5-Q": str(QROOT / ".cache" / "fe/models--nomic-ai--nomic-embed-text-v1.5"),
    "qwen3-0.6b-Q": str(QROOT / ".cache" / "fe/models--Qdrant--Qwen3-Embedding-0.6B-onnx"),
    "opentoolsearch-0.6b": str(QROOT / ".cache" / "hf" / "st/models--ai3inc--opentoolsearch-embed-0.6b"),
    "tool-embed-0.6b": str(QROOT / ".cache" / "hf" / "st/models--Lux1997--Tool-Embed-0.6B"),
}


def du(p):
    try:
        return subprocess.run(["du", "-shL", p], capture_output=True, text=True).stdout.split()[0]
    except Exception:
        return "?"


def load(m, t):
    p = OUT / m / f"{t}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(rows, key, f=lambda r: True):
    rs = [r for r in rows if f(r)]
    return f"{100 * np.mean([r[key] for r in rs]):.1f}" if rs else "-"


models = [m for m in ORDER if (OUT / m).exists()]
print("### ToolRet, dense only, complete@5 / complete@10 (%)\n")
print("| model | " + " | ".join(TR) + " | macro avg |")
print("|---" * (len(TR) + 2) + "|")
for m in models:
    cells, avg5, avg10 = [], [], []
    for t in TR:
        r = load(m, t)
        if not r:
            cells.append("-"); continue
        c5, c10 = float(pct(r["rows"], "c5")), float(pct(r["rows"], "c10"))
        avg5.append(c5); avg10.append(c10); cells.append(f"{c5:.1f} / {c10:.1f}")
    avg = f"{np.mean(avg5):.1f} / {np.mean(avg10):.1f}" + ("" if len(avg5) == len(TR) else f" ({len(avg5)} tasks)") if avg5 else "-"
    print(f"| {m} | " + " | ".join(cells) + f" | {avg} |")

print("\n### Quiver demo sets (BLIND+BLIND2+HELDOUT, 75 requests, 66 tools), complete@5 / complete@8 (%)\n")
print("| model | tool text only | tool text + example requests |")
print("|---|---|---|")
for m in models:
    cells = []
    for t in ["demo", "demo+ex"]:
        r = load(m, t)
        cells.append(f"{pct(r['rows'], 'c5')} / {pct(r['rows'], 'c8')}" if r else "-")
    print(f"| {m} | " + " | ".join(cells) + " |")

print("\n### By number of tools the request needs, complete@10 on ToolRet (all 5 tasks pooled) and complete@8 on demo (text+examples)\n")
print("| model | ToolRet 1 | ToolRet 2 | ToolRet 3+ | demo 1 | demo 2 | demo 3+ |")
print("|---|---|---|---|---|---|---|")
for m in models:
    rows = sum((load(m, t)["rows"] for t in TR if load(m, t)), [])
    d = load(m, "demo+ex")
    cells = [pct(rows, "c10", lambda r, n=n: min(r["n"], 3) == n) for n in (1, 2, 3)]
    cells += [pct(d["rows"], "c8", lambda r, n=n: min(r["n"], 3) == n) if d else "-" for n in (1, 2, 3)]
    print(f"| {m} | " + " | ".join(cells) + " |")
rows = load(models[0], "toolbench-3k")
if models:
    counts = {}
    for t in TR:
        r = load(models[0], t)
        if r:
            for row in r["rows"]:
                counts[min(row["n"], 3)] = counts.get(min(row["n"], 3), 0) + 1
    d = load(models[0], "demo+ex")
    dc = {}
    for row in (d["rows"] if d else []):
        dc[min(row["n"], 3)] = dc.get(min(row["n"], 3), 0) + 1
    print(f"\n(request counts: ToolRet {counts}; demo {dc})")

print("\n### Cost on CPU (2 shared vCPUs)\n")
print("| model | query p50 / p95 ms (batch 1) | same-run arctic-m p50 / p95 | load avg | index s per 1k tools (toolbench-1k) | size on disk |")
print("|---|---|---|---|---|---|")
for m in sorted({p.parent.name for p in OUT.glob("*/latency.json")} | set(models), key=lambda x: (ORDER + [x]).index(x)):
    lat = load(m, "latency_cuda" if (OUT / m / "latency_cuda.json").exists() else "latency") or {}
    tb = load(m, "toolbench-1k")
    idx = f"{tb['index_s'] / tb['tools'] * 1000:.0f}" if tb and tb.get("index_s") else "-"
    l = f"{lat['p50_ms']:.0f} / {lat['p95_ms']:.0f}" if lat else "-"
    ref = f"{lat['ref_arctic_p50_ms']:.0f} / {lat['ref_arctic_p95_ms']:.0f}" if "ref_arctic_p50_ms" in lat else "-"
    size = du(SIZE[m.removesuffix("+dq")]) if m.removesuffix("+dq") in SIZE else "-"
    print(f"| {m} | {l} | {ref} | {lat.get('loadavg_1m', '-')} | {idx} | {size} |")
