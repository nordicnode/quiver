"""End-to-end agent benchmark: does a real model finish the task?

Conditions (same model, same tasks, same fake servers):

* ``all``    : every upstream tool is put straight into the model's tool list (no gateway);
* ``search`` : a typical search gateway: one ``search_tools`` meta-tool doing plain BM25
               over the task text, returning the top 8, plus ``call_tool``;
* ``quiver`` : Quiver in loadout mode: ``quiver_find_tools`` loads tools into the list.
* ``pinned`` : the client sends every tool, as in ``all``, through Quiver's model proxy in
               pinned mode (``quiver.proxy``): the upstream sees a fixed tools array (search +
               ``quiver_call``), the client sees ordinary calls of the real tools. This is the
               cache-invariant product path, run for real, hidden search rounds included.

A task counts as solved when the model has called every tool the task needs. We also log
input tokens (all upstream requests, the proxy's hidden ones included), how many of them the
provider served from its prompt cache, the uncached remainder (what is billed at full price),
turns and wrong-tool calls. The model is any OpenAI-compatible endpoint; the
default is a free, keyless one (Kilo AI Gateway), so anyone can reproduce the run.

    python scripts/agent_eval.py --conditions all,quiver --tasks blind --limit 10

Every row records its run config (model, endpoint, task set, retriever, turn and search
limits, git commit) and its hash. Resuming skips only rows of the same run config, and the
report counts only that run's rows for that run's tasks, so runs with another task set,
retriever or code version never mix into the numbers. Rows written before this have no run
key and are ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quiver.catalog import Catalog
from quiver.demo import _payload, demo_records
from quiver.evals import HELDOUT, TASKS
from quiver.evals_blind import BLIND
from quiver.gateway import short_description, slim_schema
from quiver.loopguard import LoopGuard
from quiver.planner import Planner
from quiver.reducer import Reducer, ResultStore
from quiver.retrieval.bm25 import BM25Index
from quiver.retrieval.hybrid import HybridRetriever

BASE = os.environ.get("AGENT_BASE_URL", "https://ai-gateway.kilo.ai/api/v1")
MODEL = os.environ.get("AGENT_MODEL", "nvidia/nemotron-3.5-super-vl:free")
KEY = os.environ.get("AGENT_API_KEY", "")
MAX_TURNS = 12
TOOLS_PER_SEARCH = 8  # every condition's search returns this many tools

SYSTEM = (
    "You are an agent that completes tasks by calling tools. The tools are connected to fake test "
    "servers, so call them with plausible arguments (invent owner/repo names, ids and so on when the "
    "task does not give them). Do every step of the task by calling tools; do not ask the user "
    "questions. When every step is done, reply with a one-line summary and no tool call."
)
QUIVER_HINT = (
    " Start by calling quiver_find_tools with the WHOLE task in plain words. The tools it finds are "
    "added to your tool list; call them directly."
)
SEARCH_HINT = " Start by calling search_tools to find tools, then use call_tool to run them."


# Equally good routes: a step counts as done if the model used the needed tool or one of these.
ALTERNATIVES = {
    "filesystem__edit_file": {"filesystem__write_file", "github__create_or_update_file", "github__push_files"},
    "github__create_or_update_file": {"github__push_files"},
    "github__push_files": {"github__create_or_update_file"},
    "slack__slack_post_message": {"slack__slack_reply_to_thread"},
    "browser__browser_take_screenshot": {"browser__browser_snapshot"},
    "browser__browser_snapshot": {"browser__browser_take_screenshot"},
    "browser__browser_type": {"browser__browser_fill_form"},
    "browser__browser_fill_form": {"browser__browser_type"},
    "filesystem__search_files": {"filesystem__list_directory"},
    "postgres__describe_table": {"postgres__query"},
    "github__list_issues": {"github__search_repositories"},
}


def step_done(need: str, called: list[str]) -> bool:
    return need in called or bool(ALTERNATIVES.get(need, set()) & set(called))


def chat(messages, tools, retries: int = 4):
    # A cap on output: a model that degenerates into endless text (seen: 109k tokens in one
    # reply) must fail fast, not stall the run and burn the quota.
    body = {"model": MODEL, "messages": messages, "tools": tools, "temperature": 0, "max_tokens": 4096}
    data = json.dumps(body).encode()
    headers = {"content-type": "application/json", "user-agent": "quiver-eval/0.3"}
    if KEY:
        headers["authorization"] = f"Bearer {KEY}"
    for attempt in range(retries + 4):
        req = urllib.request.Request(f"{BASE}/chat/completions", data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except Exception as e:  # rate limits and transient errors
            # A concurrency limit or a dropped connection clears in seconds; a real rate
            # limit needs a longer pause.
            body = getattr(e, "read", lambda: b"")() if hasattr(e, "code") else b""
            quick = b"concurrency" in body or type(e).__name__ in ("IncompleteRead", "RemoteDisconnected")
            wait = 10 * (attempt + 1) if quick else 60 * (attempt + 1)
            print(f"    ! {type(e).__name__}: {str(e)[:120]}; retry in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("model endpoint kept failing")


def cached_of(usage: dict) -> int:
    """Prompt-cache hits as the provider reports them (OpenAI and DeepSeek styles)."""
    return int((usage.get("prompt_tokens_details") or {}).get("cached_tokens")
               or usage.get("prompt_cache_hit_tokens") or usage.get("cached_tokens") or 0)


def fn(name, desc, schema):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": schema}}


class World:
    def __init__(self, retriever: HybridRetriever, retriever_factory=None):
        # The shell server is left out: a model can do almost anything through run_command,
        # which makes "did it use the right tool" unanswerable. Tasks that need it are skipped.
        self.records = [r for r in demo_records() if r.server != "shell"]
        from quiver.expand import Expander

        Expander(Path(__file__).resolve().parents[1] / "src/quiver/data/demo_expansions.json").apply(self.records)
        self.cat = Catalog()
        for r in self.records:
            self.cat.add(r)
        retriever.build(self.records)
        self.planner = Planner(self.cat, retriever)
        self.bm25 = BM25Index()
        self.bm25.build([r for r in demo_records() if r.server != "shell"])  # baseline: no Quiver extras
        self.reducer = Reducer(ResultStore(None))
        self.retriever_factory = retriever_factory or HybridRetriever
        self._loop = None

    def enrich(self, records) -> None:
        """Give the proxy's records the same example requests the gateway's records have."""
        for r in records:
            mine = self.cat.get(r.qualified)
            if mine is not None:
                r.expansions = list(mine.expansions)

    def proxy(self, chat_fn):
        """Quiver's model proxy in pinned mode, in front of ``chat_fn``."""
        from quiver.proxy import LoadoutProxy

        async def transport(body, headers):
            return chat_fn(body["messages"], body["tools"])

        return LoadoutProxy(mode="pinned", transport=transport, max_tools=TOOLS_PER_SEARCH, enrich=self.enrich,
                            retriever_factory=self.retriever_factory)

    def run(self, coro):
        import asyncio

        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(coro)

    def tool_def(self, q):
        r = self.cat.get(q)
        return fn(q, f"[{r.server}] {short_description(r)}", slim_schema(r.input_schema))

    def run_tool(self, q, args):
        r = self.cat.get(q)
        if r is None:
            return f"Unknown tool {q}"
        raw = json.dumps(_payload(r.server, r.name, args))
        red = self.reducer.reduce(q, [{"type": "text", "text": raw}])
        return "\n".join(c["text"] for c in red.content)


def run_task(world: World, cond: str, task: str, max_turns: int = MAX_TURNS, chat_fn=None) -> dict:
    """Run one task under one condition. Returns what was called and what it cost."""
    chat_fn = chat_fn or chat
    called: list[str] = []
    wrong = 0
    in_tok = cached = 0
    proxy = None
    if cond in ("all", "pinned"):
        tools = [world.tool_def(r.qualified) for r in world.records]
        sys_msg = SYSTEM
        if cond == "pinned":
            proxy = world.proxy(chat_fn)
    elif cond == "search":
        tools = [
            fn("search_tools", "Search the tool catalog. Returns tool names, descriptions and input schemas.",
               {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}),
            fn("call_tool", "Call a tool found with search_tools.",
               {"type": "object", "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
                "required": ["name", "arguments"]}),
        ]
        sys_msg = SYSTEM + SEARCH_HINT
    else:
        tools = [fn("quiver_find_tools", "Find every tool needed for a task. Describe the WHOLE task. Loads them "
                    "into your tool list.",
                    {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]})]
        sys_msg = SYSTEM + QUIVER_HINT
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": task}]
    loaded: list[str] = []
    guard = LoopGuard() if cond == "quiver" else None
    turn = 0
    for turn in range(max_turns):
        if proxy is not None:
            resp = world.run(proxy.chat_completions({"model": MODEL, "messages": messages, "tools": tools,
                                                     "temperature": 0}))
        else:
            resp = chat_fn(messages, tools)
            usage = resp.get("usage") or {}
            in_tok += usage.get("prompt_tokens", 0)
            cached += cached_of(usage)
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls} if calls
                        else {"role": "assistant", "content": msg.get("content") or ""})
        if not calls:
            break
        for c in calls:
            name = c["function"]["name"]
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except ValueError:
                args = {}
            if name == "quiver_find_tools":
                picks = world.planner.plan(args.get("task", task), max_tools=TOOLS_PER_SEARCH)
                new = [p.tool for p in picks if p.tool not in loaded]
                loaded += new
                tools += [world.tool_def(q) for q in new]  # append-only
                out = json.dumps({"loaded": new, "tools": [{"name": q, "description": world.cat.get(q).one_line()}
                                                            for q in [p.tool for p in picks]]})
            elif name == "search_tools":
                hits = [k for k, _ in world.bm25.search(args.get("query", ""), TOOLS_PER_SEARCH, expand=False)]
                out = json.dumps([{"name": q, "description": short_description(world.cat.get(q)),
                                   "input_schema": slim_schema(world.cat.get(q).input_schema)} for q in hits])
            elif name == "call_tool":
                q = args.get("name", "")
                rec = world.cat.resolve(q)
                if rec:
                    called.append(rec.qualified)
                    out = world.run_tool(rec.qualified, args.get("arguments") or {})
                else:
                    wrong += 1
                    out = f"Unknown tool {q}"
            else:
                rec = world.cat.get(name)
                if rec:
                    called.append(name)
                    out = world.run_tool(name, args)
                    if guard and (nudge := guard.check("t", name, args, out, loaded)):
                        out += "\n" + nudge
                else:
                    wrong += 1
                    out = f"Unknown tool {name}"
            messages.append({"role": "tool", "tool_call_id": c.get("id", "x"), "content": out[:6000]})
    if proxy is not None:  # every upstream request, the proxy's hidden search rounds included
        in_tok, cached = proxy.stats["input_tokens"], proxy.stats["cached_input_tokens"]
    return {"called": called, "wrong": wrong, "input_tokens": in_tok, "cached_tokens": cached,
            "uncached_tokens": in_tok - cached, "turns": turn + 1}


def code_version() -> str:
    """The git commit the benchmark runs on, with "+dirty" when src/ or scripts/ have
    uncommitted changes (they can change the results)."""
    import subprocess

    root = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=root, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("+dirty" if dirty else "")


def run_config(tasks: str, dense: str, code: str | None = None) -> dict:
    """Everything besides the task and condition that decides a row's outcome. Resume and
    report only ever use rows whose run config matches this one exactly."""
    return {"model": MODEL, "base_url": BASE, "tasks": tasks, "dense": dense or "none", "max_turns": MAX_TURNS,
            "tools_per_search": TOOLS_PER_SEARCH, "code": code if code is not None else code_version()}


def run_key(config: dict) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="all,search,quiver")
    ap.add_argument("--tasks", default="blind", choices=["blind", "blind2", "blind3", "heldout", "tuned"])
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--dense", default="snowflake/snowflake-arctic-embed-m")
    ap.add_argument("--out", default="evals/agent_results.jsonl")
    ap.add_argument("--pause", type=float, default=10.0, help="seconds between tasks (free endpoints rate-limit)")
    args = ap.parse_args()
    from quiver.evals_blind2 import BLIND2
    from quiver.evals_blind3 import BLIND3

    sets = {"blind": BLIND, "blind2": BLIND2, "blind3": BLIND3, "heldout": HELDOUT, "tuned": TASKS}
    tasks = [t for t in sets[args.tasks]
             if not any(n.startswith("shell__") for n in t[1])][: args.limit]
    factory = HybridRetriever
    if args.dense != "none":
        from quiver.retrieval.dense import DenseIndex, FastEmbedder

        emb = FastEmbedder(args.dense)

        def factory():
            return HybridRetriever(DenseIndex(emb))

    world = World(factory(), factory)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    conds = args.conditions.split(",")
    config = run_config(args.tasks, args.dense)
    key = run_key(config)
    task_names = [t for t, _ in tasks]
    print(f"run {key}: {json.dumps(config)}", flush=True)
    done = set()
    if Path(args.out).exists():
        for line in Path(args.out).read_text().splitlines():
            r = json.loads(line)
            if r.get("run_key") == key:  # rows from another task set, retriever or code are not this run
                done.add((r["cond"], r["task"]))
    # Interleave conditions per task, so a run cut short by rate limits still gives paired results.
    with open(args.out, "a") as f:
        for i, (task, need) in enumerate(tasks):
            for cond in conds:
                if (cond, task) in done:
                    continue
                try:
                    res = run_task(world, cond, task)
                except RuntimeError as e:
                    print(f"stopping: {e}. Re-run the same command to resume.", flush=True)
                    report(args.out, conds, key, task_names)
                    return
                ok = all(step_done(n, res["called"]) for n in need)
                row = {"model": MODEL, "run_key": key, "run": config, "cond": cond, "task": task, "need": need,
                       "ok": ok, **res, "ts": time.time()}
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"[{cond}] {i + 1}/{len(tasks)} {'OK ' if ok else 'MISS'} tok={res['input_tokens']:6} "
                      f"uncached={res['uncached_tokens']:6} {task[:60]}", flush=True)
                time.sleep(args.pause)
    report(args.out, conds, key, task_names)


def report(path: str, conds: list[str], key: str, tasks: list[str]) -> dict[str, dict]:
    """Summary of one run: rows with this run key, for the tasks of this run only."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    wanted = set(tasks)
    rows = [r for r in rows if r.get("run_key") == key and r["task"] in wanted]
    by_task: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], {})[r["cond"]] = r
    paired = [t for t in tasks if t in by_task and all(c in by_task[t] for c in conds)]
    print(f"\n{len(paired)} of {len(tasks)} tasks with every condition done (run {key}, {MODEL})")
    summary: dict[str, dict] = {}
    for c in conds:
        rs = [by_task[t][c] for t in paired]
        if not rs:
            continue
        solved = sum(r["ok"] for r in rs) / len(rs)
        tok = sum(r["input_tokens"] for r in rs) / len(rs)
        turns = sum(r["turns"] for r in rs) / len(rs)
        cached = sum(r.get("cached_tokens", 0) for r in rs) / len(rs)
        # Uncached input is what is billed at the full price: the number the cache work moves.
        uncached = sum(r.get("uncached_tokens", r["input_tokens"] - r.get("cached_tokens", 0)) for r in rs) / len(rs)
        print(f"  {c:7} solved {solved:4.0%}   avg input tokens {tok:8.0f}   cached {cached:8.0f} "
              f"({cached / tok if tok else 0:.0%})   uncached {uncached:8.0f}   avg turns {turns:4.1f}")
        summary[c] = {"tasks": len(rs), "solved": solved, "input_tokens": tok, "turns": turns}
    return summary


if __name__ == "__main__":
    main()
