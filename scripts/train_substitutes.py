"""Learn how tool-to-tool similarity relates to being needed together (co-need), from public
multi-tool requests (ToolRet-Training, leakage-filtered: .cache/train_data/prepared.jsonl).

For each training request with 2+ gold tools, candidates are retrieved with BM25 from the pool
of every tool text in the training file (as Quiver would retrieve them). For each gold tool a and
each other top-10 candidate b, the pair is labelled 1 if b is also gold. Similarity s(a, b) is the
cosine of the two tools' TF-IDF vectors (name tokens and description tokens, fitted on the pool).
Output: an isotonic (pool-adjacent-violators) fit of P(co-need | s), smoothed with 2
pseudo-counts toward the base rate, as a small table:
    src/quiver/data/coneed.json  {"base": q, "edges": [...], "q": [...], "n": [...]}

    python scripts/train_substitutes.py [--rows 4000] [--data .cache/train_data/prepared.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quiver.catalog import ToolRecord  # noqa: E402
from quiver.retrieval.bm25 import BM25Index  # noqa: E402
from quiver.substitutes import TextVectors, isotonic  # noqa: E402


def tool(text: str, key: str) -> ToolRecord:
    head, _, desc = text.partition("\n")
    name = head.split(" ", 1)[1] if " " in head else head
    return ToolRecord(server="pool", name=key, title=name, description=desc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "quiver" / ".cache" / "train_data" / "prepared.jsonl"))
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--out", default=str(ROOT / "src" / "quiver" / "data" / "coneed.json"))
    ap.add_argument("--bins", type=int, default=20)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.data, encoding="utf-8")]
    rows = [r for r in rows if r["split"] == "train"]
    pool: dict[str, str] = {}
    for r in rows:
        for t in r["pos"] + r["neg"]:
            pool.setdefault(t, f"t{len(pool)}")
    recs = [tool(t, k) for t, k in pool.items()]
    bm = BM25Index(lexicon_mode="none")
    bm.build(recs)
    vec = TextVectors(recs)
    multi = [r for r in rows if len(r["pos"]) >= 2]
    random.Random(7).shuffle(multi)
    pairs: list[tuple[float, int]] = []
    for r in multi[: a.rows]:
        gold = {f"pool__{pool[t]}" for t in r["pos"]}
        cands = [k for k, _ in bm.search(r["query"], 10, expand=False)]
        for g in gold:
            for b in cands:
                if b != g:
                    pairs.append((vec.cosine(g, b), int(b in gold)))
    base = sum(y for _, y in pairs) / len(pairs)
    table = isotonic(pairs, base, bins=a.bins)
    table["base"] = base
    table["pairs"] = len(pairs)
    table["source"] = "ToolRet-Training (prepared.jsonl, train split), BM25 top-10 candidates"
    Path(a.out).write_text(json.dumps(table, indent=1))
    print(f"{len(pairs)} pairs, base co-need {base:.3f}")
    for lo, q, n in zip(table["edges"], table["q"], table["n"], strict=True):
        print(f"  s >= {lo:.2f}: P(co-need) {q:.3f}  lift {q / base:.2f}  (n={n})")


if __name__ == "__main__":
    main()
