"""Shared loaders for the embedding eval. Reads Quiver; never writes to it."""
import json, sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
QUIVER = Path(os.environ.get("QUIVER_ROOT", HERE.parents[1]))
sys.path.insert(0, str(QUIVER / "src")); sys.path.insert(0, str(QUIVER / "scripts"))
os.environ.setdefault("FASTEMBED_CACHE_PATH", str(QUIVER / ".cache/fe"))
os.environ.setdefault("HF_HOME", str(QUIVER / ".cache" / "hf"))
from toolret_eval import load  # noqa
from quiver.retrieval.dense import doc_text  # noqa

TOOLRET = QUIVER / ".cache/toolret"
TASKS = {"restgpt-tmdb": 300, "restgpt-spotify": 300, "taskbench-daily": 300, "ultratool": 300, "toolbench": 200}

def toolret(task):
    if task.startswith("toolbench-") and task.endswith("k"):
        size = int(task[len("toolbench-"):-1]) * 1000
        # ToolBench's own corpus is ~13.9k tools: too slow for 0.6B models on 2 shared CPUs.
        # Keep every tool the 200 sampled queries need, plus seeded random distractors up to `size`.
        import random
        recs, queries = load(TOOLRET, "toolbench", 200, 7)
        gold = {i for _, n in queries for i in n}
        keep = [r for r in recs if r.source_id in gold]
        rest = [r for r in recs if r.source_id not in gold]
        random.Random(7).shuffle(rest)
        recs = keep + rest[: size - len(keep)]
    else:
        recs, queries = load(TOOLRET, task, TASKS[task], 7)
    docs = [doc_text(r, examples=False) for r in recs]
    ids = [r.source_id for r in recs]
    return ids, docs, queries

def demo(with_examples: bool):
    from quiver.demo import demo_records
    from quiver.evals import HELDOUT
    from quiver.evals_blind import BLIND
    from quiver.evals_blind2 import BLIND2
    recs = demo_records()
    if with_examples:
        ex = json.load(open(QUIVER / "src/quiver/data/demo_expansions.json"))
        bypre = {k.split(":")[0]: v for k, v in ex.items()}
        for r in recs:
            r.expansions = list(bypre.get(r.qualified, []))
    ids = [r.qualified for r in recs]
    docs = [doc_text(r, examples=with_examples) for r in recs]
    qs = [(q, list(n)) for q, n in BLIND + BLIND2 + HELDOUT]
    return ids, docs, qs
