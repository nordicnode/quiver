"""Train Quiver's shipped lexicon from public (request, tool) pairs.

Uses ToolRet training tasks only. Every task Quiver is evaluated on (ToolBench, APIGen,
RestGPT, TaskBench, UltraTool, and Quiver's own sets) is excluded, so the lexicon never
sees an evaluation request.

    python scripts/train_lexicon.py --data .cache/toolret
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pyarrow.parquet as pq

from quiver.lexicon import _DATA, Lexicon

TRAIN = ["toolace", "metatool", "toolalpaca", "apibank", "toollens", "tooleyes", "rotbench", "toolemu",
         "t-eval-dialog", "t-eval-step", "gta", "gpt4tools", "autotools-food", "autotools-music",
         "autotools-weather", "reversechain", "tool-be-honest", "appbench"]
EVAL = {"toolbench", "toolbench-sam", "apigen", "restgpt-tmdb", "restgpt-spotify", "taskbench-daily", "ultratool"}


def user_text(q: str) -> str:
    """Multi-turn queries ("user: ... assistant: ...") keep only what the user said."""
    if "assistant:" not in q:
        return q
    parts = [p for p in q.split("\n\n") if p.lower().startswith("user:")]
    return " ".join(p[5:] for p in parts) or q


def tool_text(doc) -> str:
    if isinstance(doc, str):
        try:
            doc = json.loads(doc)
        except ValueError:
            return doc
    if not isinstance(doc, dict):
        return str(doc)
    name = str(doc.get("name") or doc.get("api_name") or doc.get("tool_name") or "")
    desc = str(doc.get("description") or doc.get("desc") or "")
    params = doc.get("parameters") or doc.get("arguments") or {}
    pnames = " ".join(params.get("properties", params).keys()) if isinstance(params, dict) else ""
    return f"{name} {desc} {pnames}"


def pairs(data: Path):
    for t in TRAIN:
        assert t not in EVAL
        f = data / f"q_{t}.parquet"
        if not f.exists():
            print("missing", t, file=sys.stderr)
            continue
        for r in pq.read_table(f).to_pylist():
            q = user_text(r["query"])
            for lab in json.loads(r["labels"]):
                if lab.get("doc"):
                    yield q, tool_text(lab["doc"]), t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".cache/toolret")
    ap.add_argument("--out", default=str(_DATA))
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--min-lift", type=float, default=4.0)
    ap.add_argument("--min-sources", type=int, default=3)
    args = ap.parse_args()
    ps = list(pairs(Path(args.data)))
    lex = Lexicon.fit(ps, min_count=args.min_count, min_lift=args.min_lift, min_df=5, min_sources=args.min_sources)
    lex.save(Path(args.out))
    print(f"{len(ps)} pairs -> {len(lex.links)} learned features -> {args.out}")


if __name__ == "__main__":
    main()
