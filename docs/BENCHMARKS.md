# Benchmarks

Everything here runs on the built-in demo fleet: 10 fake MCP servers (GitHub, filesystem,
shell, Slack, Postgres, browser, calendar, Jira, Sentry, Docker), 66 tools, with descriptions
modelled on the real servers, near-duplicates included. Small and synthetic: use it as a
regression suite, not a leaderboard.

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
