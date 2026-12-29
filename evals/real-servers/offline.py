"""Run the real-server suite offline, from the tool lists the 8 servers really returned.

The tool definitions in ``tests/data/real_servers_tools.json`` were captured from the live
servers on 2026-12-29 (filesystem 14, memory 9, thinking 1, git 15, fetch 1, time 3,
sqlite 6, deepwiki 3 = 52 tools). This runs the same 12 tasks as ``suite.py`` through the
same ``Gateway.find`` without starting any server. It is a regression check, not a tuning
set.

Usage: python evals/real-servers/offline.py [--dense MODEL]
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import anyio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from suite import TASKS

from quiver.catalog import ToolRecord
from quiver.config import Config
from quiver.gateway import Gateway

FIXTURE = HERE.parent.parent / "tests" / "data" / "real_servers_tools.json"


def records() -> list[ToolRecord]:
    return [ToolRecord(server=d["server"], name=d["name"], description=d.get("description") or "",
                       input_schema=d.get("input_schema") or {"type": "object", "properties": {}},
                       annotations=d.get("annotations"), title=d.get("title"))
            for d in json.loads(FIXTURE.read_text())]


def offline_gateway(dense_model: str | None = None, data_dir: str | None = None) -> Gateway:
    cfg = Config()
    s = cfg.settings
    s.data_dir = Path(data_dir or tempfile.mkdtemp(prefix="quiver-real-"))
    s.max_tools = 8
    if dense_model:
        s.dense_backend, s.dense_model = "fastembed", dense_model
        cache = os.environ.get("QUIVER_MODEL_CACHE")  # reuse an existing fastembed cache
        if cache and not (s.data_dir / "models").exists():
            (s.data_dir / "models").symlink_to(Path(cache).resolve())
    gw = Gateway(cfg)
    recs = records()
    gw.pool.all_tools = lambda: recs  # type: ignore[method-assign]
    gw.rebuild()
    return gw


async def run(dense_model: str | None = None, verbose: bool = True) -> int:
    gw = offline_gateway(dense_model)
    complete = 0
    for task, groups in TASKS:
        out = await gw.find(task, max_tools=8, load=False, explain=True, session="suite")
        names = [x["name"] for x in out["tools"]]
        hits = [any(n in names for n in g) for g in groups]
        complete += all(hits)
        if verbose:
            print(f"{'OK  ' if all(hits) else 'MISS'} {task}")
            for x in out["tools"]:
                print(f"      {x['name']:38} {'; '.join(x.get('why', []))[:90]}")
            if not all(hits):
                print("    missing:", [g for g, h in zip(groups, hits, strict=True) if not h])
    print(f"\n{gw.retriever.mode}: complete {complete}/{len(TASKS)}")
    return complete


if __name__ == "__main__":
    model = sys.argv[sys.argv.index("--dense") + 1] if "--dense" in sys.argv else None
    anyio.run(run, model)
