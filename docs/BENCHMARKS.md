# Benchmarks

Everything here runs on the built-in demo fleet: 10 fake MCP servers (GitHub, filesystem,
shell, Slack, Postgres, browser, calendar, Jira, Sentry, Docker), 66 tools, with descriptions
modelled on the real servers, near-duplicates included. Small and synthetic: use it as a
regression suite, not a leaderboard.

## Agent benchmark (blind set 3)

`python scripts/agent_eval.py --tasks blind3`, with the model set through `AGENT_BASE_URL`,
`AGENT_MODEL` and `AGENT_API_KEY`. Blind set 3 was written before tuning. Tasks that need the
shell server are left out (as in section 2 below), which leaves 28. Same model, same fake
servers, three setups (defined in section 2). The model we tested with was DeepSeek V4 Flash;
the script works with any OpenAI-compatible API. Raw rows: `evals/agent_blind3_deepseek.jsonl`.

| Setup | Solved | Avg input tokens per task | Avg turns |
|---|---|---|---|
| all tools | 82% (23/28) | 40,354 | 6.5 |
| search gateway | 86% (24/28) | 20,719 | 8.0 |
| **Quiver** | **86% (24/28)** | **12,173** | **6.8** |

With 28 tasks, one task is about 3.6 points, so the accuracy differences are within one task:
call it a tie. The token difference is the result: Quiver used about 3.3x fewer input tokens
than all tools and about 1.7x fewer than the search gateway, which also needed more turns.

### Earlier runs: 23 tasks, two free models

The same kind of test on the older blind set (details in section 2 below):

| Model | Setup | Tasks solved | Input tokens per task (average) |
|---|---|---|---|
| Nemotron (free) | Quiver | 91% | 11.3k |
| | All tools | 91% | 53.5k |
| | Tool-search gateway | 96% | 8.0k |
| free-ai | Quiver | 87% | 13.4k |
| | All tools | 87% | 35.7k |
| | Tool-search gateway | 78% | 11.2k |

Quiver always used far fewer tokens than loading every tool. Against a plain search gateway
the picture is mixed: with Nemotron, search solved one more task and used fewer tokens.

## How to reproduce

```bash
python scripts/agent_eval.py --tasks blind3     # agent runs; set AGENT_BASE_URL, AGENT_MODEL, AGENT_API_KEY
python scripts/toolret_eval.py --data .cache/toolret --tasks toolbench --limit 200 --dense none
python scripts/toolret_eval.py --data .cache/toolret --tasks toolbench --limit 200 --offset 200 --dense none
quiver eval                                     # built-in tool-finding benchmark
python scripts/bench_latency.py                 # speed
```

The README's benchmark cards are drawn by `docs/assets/make_benchmark_cards.py` from the
numbers on this page (`pip install cairosvg` for the PNG copies).

## Prompt cache in pinned mode (observation, not a benchmark)

In pinned mode the tools array sent to the provider never changes during a conversation, so
the provider's prompt cache keeps matching. In one observed session through the proxy, with
DeepSeek as the provider, its usage dashboard showed about 90 to 98% of each turn's input served from cache.
This was read off the dashboard for one session, not measured in a controlled run. The
offline stub benchmark (no real model) in [STATUS.md](../STATUS.md) is the controlled
counterpart.

## v0.3.1 headline (blind set 3)

Blind set 3 (30 tasks, `evals_blind3.py`) was written and committed before any v0.3 change
and never used to choose one. v0.3 was measured on it once when frozen; v0.3.1's changes came
from ToolRet and the dev sets, then blind set 3 was run again.

| Setup | @3 | @5 | @8 |
|---|---|---|---|
| Plain BM25 over the task text | 37% | 53% | 57% |
| Quiver v0.3 (frozen), hybrid | 63% | 83% | 90% |
| **Quiver v0.3.1, hybrid** | **67%** | **90%** | **93%** |
| Quiver v0.3.1, keyword only | 77% | 87% | 90% |

## Outside benchmark: ToolRet

`scripts/toolret_eval.py` runs Quiver on [ToolRet](https://arxiv.org/abs/2503.01763) tasks:
tools and requests written by other people. Each task's own tool set is the corpus, the way a
gateway sees one user's servers. TMDB, Spotify, UltraTool and APIGen were used as dev sets
while fixing v0.3.1. **ToolBench was never looked at while tuning.** No LLM-written example
requests are used here. "complete@k" means every labelled tool is in the top k.

### ToolBench, held out (re-measured 2026-12-29)

Keyword-only Quiver (`--dense none`) against plain BM25 on two disjoint slices of the same
shuffled request list (seed 7): the first 200 requests, and the next 200, which were never
looked at before this run. 13,862 tools. Both slices were run with the fixed harness:
`to_record` used to drop ToolBench's `required_parameters` and `optional_parameters`, so tools
were indexed with no arguments; earlier ToolBench numbers (36.5% vs 33.0% at 5 tools) came from
that harness and are withdrawn.

```bash
python scripts/toolret_eval.py --data .cache/toolret --tasks toolbench --limit 200 --dense none
python scripts/toolret_eval.py --data .cache/toolret --tasks toolbench --limit 200 --offset 200 --dense none
```

| Requests | Search | complete@5 | recall@5 | complete@10 | recall@10 |
|---|---|---|---|---|---|
| 1-200 (192 multi-tool) | Plain BM25 | 34.0% | 52.4% | 45.0% | 61.4% |
| | Quiver, keyword | 35.0% | 52.8% | 48.0% | 63.0% |
| 201-400 (196 multi-tool) | Plain BM25 | 27.0% | 46.8% | 37.0% | 54.9% |
| | Quiver, keyword | 28.0% | 48.0% | 39.5% | 58.0% |

At 5 tools Quiver leads by one point on each slice, which is two requests out of 200: read it
as a tie. At 10 tools it leads by 3.0 and 2.5 points. The earlier claim of a 3.5-point lead at 5
tools did not hold up: with the old harness it was already gone on requests 201-400 (27.5% vs
28.0%), and with the fixed harness the lead is within noise on both slices. So on outside single-search retrieval,
Quiver's search currently matches plain keyword search; its gains show up in whole-task agent
runs (the agent benchmark above), where planning, prerequisite closure and the stable prompt
matter more than the rank of one search.

Timing on this run: about 50 ms per request for BM25 and 420 to 440 ms for the Quiver planner,
with both slices running at once on a 2-core sandbox (the Speed section below has the
single-run figure).

### Other ToolRet tasks

| Task (tools) | Plain BM25 @5 | Quiver @5 | Plain BM25 @10 | Quiver @10 |
|---|---|---|---|---|
| TMDB (54), keyword, dev set | 24.1% | 48.1% | 33.3% | 57.4% |
| Spotify (40), hybrid, dev set | 25.0% | 40.0% | 52.5% | 55.0% |
| UltraTool (1,171), hybrid, dev set | 27.3% | 28.7% | 43.0% | 50.3% |
| APIGen (3,605), keyword, dev set | 71.0% | 75.3% | 77.7% | 81.0% |
| TaskBench daily (40), keyword | 82.5% | 82.5% | 97.5% | 95.0% |

TMDB, Spotify, UltraTool and APIGen were used to tune v0.3.1, so their gains are not evidence
of generalisation. Gains are largest when one request needs a chain of tools from one API
(TMDB: "the keywords of the most popular movie" needs `movie_popular` and then
`movie_{id}_keywords`, which prerequisite closure supplies). They are smallest on huge
single-step catalogs. UltraTool exposed a real weakness in v0.3: long, wordy requests split
into detail fragments that each claimed a slot (13.7% at 5 tools before the fix).

## Speed

`scripts/bench_latency.py`, laptop-class CPU in the sandbox, warm:

| Corpus | Mode | p50 | p95 |
|---|---|---|---|
| Demo fleet (66 tools) | keyword | 1.0 ms | 1.7 ms |
| Demo fleet (66 tools) | hybrid (snowflake-arctic-embed-m) | 127 ms | 193 ms |
| ToolBench (13,862 tools) | keyword | about 160 ms | n/a |

## 1. Retrieval: is every needed tool in the loadout?

`quiver eval`. Three task sets:

- **blind** (25 tasks, `evals_blind.py`): written and committed before any v0.2 tuning,
  measured once on the frozen config. **Report this one.**
- **heldout** (20): used as the dev set while tuning v0.2.
- **tuned** (25): the set v0.1 was developed on.

Blind set, "complete" = every needed tool in the top k:

| Setup | @3 | @5 | @8 | recall @5 |
|---|---|---|---|---|
| Plain BM25 over the task text (typical gateway) | 36% | 48% | 52% | 63% |
| Quiver v0.1 (bge-small, planner only) | 40% | 64% | 84% | 75% |
| **Quiver v0.2** (snowflake-arctic-embed-m, signals, example requests) | **60%** | **88%** | **92%** | **95%** |
| Quiver v0.2, keyword only (no embedding model) | 68% | 84% | 92% | 91% |

Ablations on the dev set (heldout, complete @5 / @8):

| Change | @5 | @8 |
|---|---|---|
| bge-small dense + planner | 55% | 75% |
| snowflake-arctic-embed-m | 75% | 95% |
| + signals (app affinity, argument affordance, prerequisite closure) | 80% | 95% |
| + LLM-written example requests | **90%** | **100%** |
| + jina-reranker-v1-turbo (on top) | 90% | 100% (6x slower: off by default) |

Other embedding models tried (dev set, planner, @8): bge-base 85-95%, nomic-v1.5-Q 80%,
gte-base 80%, Qwen3-Embedding-0.6B-Q 90%.

## 2. End to end: does a real model finish the task?

`python scripts/agent_eval.py`. Same model, same tasks, three setups:

- **all**: every tool goes straight into the model's tool list (no gateway);
- **search**: a typical search gateway (`search_tools` doing BM25 top 8, plus `call_tool`);
- **quiver**: Quiver loadout mode (`quiver_find_tools` adds tools to the list).

A task is solved when the model called every needed tool, or an equally good alternative
(for example, committing the fixed file on GitHub instead of editing it locally). The shell
server is left out, because `run_command` can stand in for almost anything. That leaves
23 of the 25 blind tasks. Free keyless endpoints, so anyone can reproduce it.

**Model: APIsFreeLLM `free-ai`** (underlying model not disclosed), blind set, 2026-12-29:

| Setup | Solved | Avg input tokens per task | Avg turns |
|---|---|---|---|
| all tools | 87% | 35,719 | 5.2 |
| search gateway | 78% | 11,185 | 5.8 |
| **Quiver** | **87%** | **13,420** | **5.0** |

Quiver matches dumping all 64 tools on the model, with 62% fewer input tokens, and solves
9 points more tasks than a search gateway. The remaining Quiver misses were model
behaviour, not missing tools: in one task it assigned a Jira ticket without creating it,
and in two it got stuck re-running a lookup against the fake data.

Expect the gap to widen with bigger fleets. At 64 tools, "all tools" still fits. Published
results show accuracy and cost getting worse as tool counts grow, and expose-all is
infeasible at several hundred tools (Alibaba, arXiv 2607.15593).

**Model: NVIDIA Nemotron 3.5 Super (free, via Kilo AI Gateway)**, blind set, 23 tasks, 2026-12-29:

| Setup | Solved | Avg input tokens per task | Avg turns |
|---|---|---|---|
| all tools | 91% | 53,516 | 7.3 |
| search gateway | 96% | 7,960 | 6.1 |
| **Quiver** | **91%** | **11,278** | **6.7** |

Quiver matches all tools on accuracy with 79% fewer input tokens. Unlike the free-ai run,
the plain search gateway did slightly better here (96% vs 91%, one task out of 23) and used
fewer tokens, so this run does not show Quiver beating search on accuracy. Both Quiver
misses look like model behaviour: in one it searched Jira instead of creating the ticket
before assigning it, and in the other it ran ad-hoc queries and file reads instead of
calling the explain-query tool. I did not confirm whether that tool was in the loadout.
With 23 tasks, one task is 4 points, so differences this small are noise.

Raw rows: `evals/agent_blind.jsonl`.
