"""Usage lane on the demo blind sets (keyword): main vs lane with an empty usage memory vs lane
with usage memory seeded from the ToolBench log (whose tools are not in the demo catalog)."""

from __future__ import annotations

import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WT / "src")]

from quiver.catalog import Catalog
from quiver.evals import demo_records_expanded
from quiver.evals_blind import BLIND
from quiver.evals_blind2 import BLIND2
from quiver.evals_blind3 import BLIND3
from quiver.evals_blind4 import BLIND4
from quiver.planner import Planner
from quiver.retrieval.hybrid import HybridRetriever
from quiver.usage import UsageStore

recs = demo_records_expanded(True)  # as `quiver eval` does (examples on)
cat = Catalog()
for r in recs:
    cat.add(r)
retr = HybridRetriever()
retr.build(recs)
seeded = UsageStore()
seeded.import_jsonl(WT / "evals/usage-lane/toolbench_log_400_1100.jsonl")
setups = {"main": Planner(cat, retr, None), "lane, empty memory": Planner(cat, retr, UsageStore()),
          "lane, ToolBench log seeded": Planner(cat, retr, seeded)}
for label, p in setups.items():
    p.use_lane = label != "main"
for name, tasks in (("blind", BLIND), ("blind2", BLIND2), ("blind3", BLIND3), ("blind4", BLIND4)):
    print(f"\n{name}: {len(tasks)} tasks")
    plans = {}
    for label, p in setups.items():
        cells = []
        for k in (3, 5, 8):
            got = [[x.tool for x in p.plan(t, max_tools=k)] for t, _ in tasks]
            plans[(label, k)] = got
            c = sum(all(n in g for n in need) for g, (_, need) in zip(got, tasks, strict=True))
            cells.append(f"@{k} {100 * c / len(tasks):4.0f}%")
        same = all(plans[(label, k)] == plans[("main", k)] for k in (3, 5, 8))
        print(f"  {label:28} " + "  ".join(cells) + ("   (identical to main)" if same else "   (DIFFERS)"))
