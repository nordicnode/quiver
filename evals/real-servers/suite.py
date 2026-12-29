"""12-task loadout suite against real MCP servers (see quiver.yaml).

Usage: QUIVER_TEST_DIR=/path/to/scratch python suite.py [quiver.yaml] [--e2e]
A task is complete if every needed tool group has a representative in the k=8 loadout.
Baseline 2026-12-29 (commit 5b8873b): keyword 7/12, hybrid 9/12.
"""
import json
import os
import sys
import time

import anyio

from quiver.config import load_config
from quiver.gateway import Gateway

# task -> list of groups; a group is satisfied if any tool in it is in the loadout
TASKS = [
 ("read my notes file and remember who the budget owner is",
  [["filesystem__read_text_file","filesystem__read_file"],["memory__create_entities","memory__add_observations"]]),
 ("what are total sales by product in the shop database",
  [["sqlite__read_query"],["sqlite__list_tables","sqlite__describe_table"]]),
 ("show the recent git history and whether the working tree is clean",
  [["git__git_log"],["git__git_status"]]),
 ("fetch https://example.com and save a summary to a file",
  [["fetch__fetch"],["filesystem__write_file","filesystem__edit_file"]]),
 ("what time is it in London and Tokyo right now",
  [["time__get_current_time"]]),
 ("find files mentioning budget and show me the matching lines",
  [["filesystem__search_files"],["filesystem__read_text_file","filesystem__read_file"]]),
 ("create a new branch called feature-x and switch to it",
  [["git__git_create_branch"],["git__git_checkout"]]),
 ("what do you remember about Sam",
  [["memory__search_nodes","memory__open_nodes","memory__read_graph"]]),
 ("how does facebook/react handle hooks internally, check the docs",
  [["deepwiki__ask_wiki_question","deepwiki__read_wiki_contents"]]),
 ("think through whether to migrate the database step by step",
  [["thinking__sequentialthinking"]]),
 ("list everything in my folder with sizes and modification dates",
  [["filesystem__list_directory_with_sizes","filesystem__directory_tree"],["filesystem__get_file_info"]]),
 ("add a new order for a widget totalling 200 to the database",
  [["sqlite__write_query"],["sqlite__list_tables","sqlite__describe_table"]]),
]

async def main():
    args=[a for a in sys.argv[1:] if not a.startswith("--")]
    cfg_path = args[0] if args else "quiver.yaml"
    t0=time.time()
    async with Gateway(load_config(cfg_path)) as gw:
        print(f"startup+index {time.time()-t0:.1f}s  tools={len(gw.catalog)} mode={gw.retriever.mode} blocked={sorted(gw.blocked)}")
        print("servers:", gw.catalog.servers())
        all_chars=sum(len(json.dumps(gw.describe(r))) for r in gw.catalog)
        print(f"all-tools schema chars={all_chars} (~{all_chars//4} tok)")
        complete=0; groups_hit=0; groups_tot=0; load_chars=[]
        for task, groups in TASKS:
            t=time.time()
            out=await gw.find(task, max_tools=8, load=False, explain=True, session="suite")
            names=[x["name"] for x in out["tools"]]
            hits=[any(n in names for n in g) for g in groups]
            complete+=all(hits); groups_hit+=sum(hits); groups_tot+=len(groups)
            load_chars.append(sum(len(json.dumps(x)) for x in out["tools"]))
            print(f"\n{'OK ' if all(hits) else 'MISS'} {task}  ({time.time()-t:.2f}s)")
            print("   ", ", ".join(names))
            if not all(hits):
                print("    missing:", [g for g,h in zip(groups,hits) if not h])
        print(f"\ncomplete {complete}/{len(TASKS)}  groups {groups_hit}/{groups_tot}  "
              f"avg loadout chars={sum(load_chars)//len(load_chars)} vs all {all_chars} "
              f"({all_chars/max(1,sum(load_chars)/len(load_chars)):.1f}x smaller)")

        if "--e2e" not in sys.argv:
            return
        print("\n--- end-to-end calls through the gateway ---")
        calls=[
         ("filesystem__read_text_file", {"path": os.path.expandvars("${QUIVER_TEST_DIR}/notes.txt")}),
         ("sqlite__read_query", {"query":"select product, sum(total) as s from orders group by product"}),
         ("git__git_log", {"repo_path": os.path.expandvars("${QUIVER_TEST_DIR}/quiver-repo"),"max_count":3}),
         ("time__get_current_time", {"timezone":"Europe/London"}),
         ("memory__create_entities", {"entities":[{"name":"Sam","entityType":"person","observations":["budget owner"]}]}),
         ("memory__search_nodes", {"query":"Sam"}),
         ("fetch__fetch", {"url":"https://example.com"}),
         ("deepwiki__read_wiki_structure", {"repoName":"facebook/react"}),
        ]
        for name,args in calls:
            t=time.time()
            try:
                out=await gw.call(name,args,session="e2e")
                txt=json.dumps(out.result if hasattr(out,'result') else out, default=str)[:220]
                print(f"{name}: {time.time()-t:.1f}s {txt}")
            except Exception as e:
                print(f"{name}: FAIL {type(e).__name__} {e} ({time.time()-t:.1f}s)")
if __name__ == "__main__":
    anyio.run(main)
