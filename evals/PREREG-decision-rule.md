# Pre-registration: the default decision rule and a fresh re-test of the three opt-in features

Written 2026-12-30 before any fresh-data evaluation, and committed before it is run.

## Why

Learned fusion (`QUIVER_FUSION=learned`), request splitting (`QUIVER_SPLIT=1`) and the
named-server cap (`settings.named_server_cap`) helped or held on outside benchmarks but
were blocked by the small demo blind sets (20 to 30 tasks, read many times, written
alongside the hand rules we want to replace). The owner's standing rule is that defaults
are chosen on outside benchmarks, never on our own sets. This run changes the rule and
re-tests the three features under it on fresh data that no feature has seen.

## 1. The new rule (AGENTS.md and docs/HANDOFF.md §5)

> Shipping defaults is decided on outside benchmarks (ToolRet, ToolBench), never on our
> own sets. A change becomes a default when the summed complete@5 + complete@10 across the
> held-out ToolRet sets improves and no single outside set drops by more than 1 point at
> either k. The demo blind sets are a regression guard only: pool all of them (blind to
> blind4, about 105 tasks) and block a default only if the pooled set drops by more than 3%
> of tasks at k=5 or k=8, or any single task class collapses (for example the 1-tool
> bucket). Write the tolerances down before any run and never adjust them after seeing
> results.

Tolerances below are written before the run and are not adjusted afterwards. The rule text
predates the blind5 set written for this run; blind5 joins the pooled demo guard, so the
operational pool is blind1–5 (135 tasks) and the 105-task blind1–4 pool is reported
separately alongside blind5.

### Operational definitions

**Outside sets (fresh, decide):** the 24 sets in §2 ("Fresh confirmation data"), measured
through the harness in §3 in keyword mode and (where feasible) hybrid mode.

A feature **passes the outside test in a mode** when both hold against main:

- (a) **Sum improves**: `Σ_sets [complete@5 + complete@10]` over the fresh outside sets for
  that mode is strictly greater than main's. Complete@k is the percentage of a set's
  requests where every needed tool is in the loadout of size k, to 2 decimals.
- (b) **No single set drops**: for every fresh outside set and k ∈ {5, 10}, the feature's
  complete@k is not more than 1.0 percentage point below main's (a drop of exactly 1.0 is
  allowed; more blocks).

**Demo guard (blocks only):** the pooled demo blind sets blind1–5 = 135 tasks (25 + 30 + 30
+ 20 + 30). Pooled complete@k is the share of the 135 tasks where every needed tool is in
the loadout of size k, k = 5 and k = 8. The guard blocks a feature when either holds:

- (c) the pooled complete@5 or complete@8 is more than 3.0 percentage points below main's
  (3% of 135 tasks = 4.05 tasks: a drop of 5 or more tasks blocks, 4 tasks = 2.96 points
  does not); or
- (d) any single task class collapses: class = the number of tools the task needs (1, 2, 3,
  4; the pooled set has 55 / 51 / 17 / 12 tasks in those classes, all ≥ 10), and a class
  collapses when its complete@5 or complete@8 is more than 10.0 percentage points below
  main's.

The demo dev sets (heldout, tuned) are sanity checks only and take no part in the decision.

**All three together** is measured too (condition `all3`). It is the joint check: it is
reported against the same rule, and if it fails the outside test while individual features
pass, the features are not flipped on the strength of their individual passes alone.

**Feature passes iff** it passes the outside test in keyword mode (all 24 sets) **and** on
the hybrid subset (22 sets, §3) **and** the demo guard does not block it.

## 2. Fresh confirmation data (prepared and committed before any run)

- **ToolBench requests 400–1099.** `q_toolbench.parquet` has 1,100 requests. Seed-7 order,
  `random.Random(7).shuffle(rows)`, rows `[400:1100]` — the same shuffle
  `scripts/toolret_eval.py` uses (`--offset 400 --limit 700`). This slice was only ever
  used as the usage-lane log (`evals/PREREG-usage-lane.md`), never as a test slice for
  these three features. The usage lane is unseeded in every run: an empty in-memory
  `UsageStore` (no `--usage-log`), `planner.usage.log_size() == 0`, so the lane is inactive
  (it needs ≥ 20 logged requests).
- **ToolRet test sets never evaluated on.** Every ToolRet eval set name was checked against
  the repo's evals, docs, STATUS.md, scripts and experiment JSONs (`rg` over the repo).
  Evaluated before (excluded): `toolbench` requests 0–399, `toollens`, `reversechain`,
  `t-eval-step`, `autotools-music`, `apibank`, `appbench`, and the dev sets `restgpt-tmdb`,
  `restgpt-spotify`, `taskbench-daily`, `ultratool`, `apigen`. Never evaluated (fresh, all
  23), each at seed 7, offset 0, limit 200 — the same limit convention as the existing
  blind sets; sets with fewer than 200 rows use all their requests:

  | Set | requests used | rows in file |
  |---|---|---|
  | autotools-food | 22 | 22 |
  | autotools-weather | 11 | 11 |
  | craft-math-algebra | 200 | 280 |
  | craft-tabmwp | 174 | 174 |
  | craft-vqa | 200 | 200 |
  | gorilla-huggingface | 200 | 500 |
  | gorilla-pytorch | 43 | 43 |
  | gorilla-tensor | 55 | 55 |
  | gpt4tools | 32 | 32 |
  | gta | 14 | 14 |
  | metatool | 200 | 200 |
  | mnms | 33 | 33 |
  | rotbench | 200 | 550 |
  | t-eval-dialog | 50 | 50 |
  | taskbench-huggingface | 23 | 23 |
  | taskbench-multimedia | 40 | 40 |
  | tool-be-honest | 200 | 350 |
  | toolace | 200 | 1000 |
  | toolalpaca | 94 | 94 |
  | toolbench-sam | 197 | 197 |
  | toolemu | 38 | 38 |
  | tooleyes | 95 | 95 |
  | toolink | 200 | 497 |

  Caveat recorded now: thirteen of them are in `scripts/train_lexicon.py`'s TRAIN list
  (the shipped `lexicon.json` was fit on them: `autotools-food`, `autotools-weather`,
  `gpt4tools`, `gta`, `metatool`, `rotbench`, `t-eval-dialog`, `tool-be-honest`,
  `toolace`, `toolalpaca`, `toolbench-sam`, `toolemu`, `tooleyes`); the lexicon is a fixed
  artefact and none of the three features touches it, and none of these sets was ever
  evaluated on. The other ten (`craft-math-algebra`, `craft-tabmwp`, `craft-vqa`,
  `gorilla-huggingface`, `gorilla-pytorch`, `gorilla-tensor`, `mnms`,
  `taskbench-huggingface`, `taskbench-multimedia`, `toolink`) were never used for any fit
  or evaluation. Both the full 24-set outside total and the 10-set clean subset (plus
  ToolBench 400–1099) are reported.
- **New demo blind set** `src/quiver/evals_blind5.py`: 30 tasks in natural, varied phrasing
  over the demo fleet tools — 10 needing 2 tools, 10 needing 3, 10 needing 4. Written and
  committed before any run, without looking at planner output.
- Fresh total: ToolBench 400–1099 (700 requests) + 23 never-evaluated sets (2,521
  requests) = 3,221 requests per condition and mode.

## 3. Harness and commands

One harness, `scripts/experiments/rule_eval.py`, measures all five conditions through
**`Gateway.find`**, which runs `planner.plan` and then `Gateway.cap_per_server`, so learned
fusion, request splitting and the named-server cap all act on the same code path and the
same sets:

| Condition | Setting |
|---|---|
| `baseline` (main's defaults) | `QUIVER_FUSION=rrf`, `QUIVER_SPLIT=0`, `named_server_cap=False` |
| `fusion` | `QUIVER_FUSION=learned` |
| `split` | `QUIVER_SPLIT=1` |
| `named_cap` | `settings.named_server_cap=True` |
| `all3` | all three on |

- **ToolRet servers.** For the gateway path a ToolRet corpus is split into servers by its
  tool names: one server per API, the tool name before its last underscore (ToolBench tools
  are named `<API>_<endpoint>`), else the tool itself. A single "toolbench" server holding
  13,862 tools would make the per-server cap cut every loadout to 60% of k and the
  named-server branch could never fire. Every condition sees the same servers.
- **Keyword mode** (`--dense none`) on every fresh set.
- **Hybrid mode** (`--dense snowflake/snowflake-arctic-embed-m`, fastembed, CPU) on the 22
  fresh outside sets whose catalog has ≤ 4,000 tools, and on the demo sets. ToolBench
  (13,862 tools) and `toolace` (16,072 tools) are excluded from hybrid: at ~7.7 docs/s on
  this shared desktop, embedding one such catalog is ~30 min before planning, and dense
  planning over them for 700–200 requests × 2 k × 5 conditions is not feasible here; their
  keyword numbers decide.
- **Possibly earlier-measured slices for parity.** `--sets old` runs the old slices with
  recorded numbers: demo sets through the gateway (recorded in
  `evals/named-server-cap/main.json`) and ToolBench 0–399 (recorded planner-only in
  `evals/real-fixes/main.json`).
- k = 5 and 10 for ToolRet; k = 3, 5, 8 for demo; complete@k and recall@k, split by number
  of tools needed (buckets 1, 2, 3, 4+).

Commands (run once each after this file is committed):

```
PYTHONPATH=src .venv/bin/python -u scripts/experiments/rule_eval.py --sets outside \
    --label fresh-keyword --out evals/decision-rule/outside-keyword.json
PYTHONPATH=src .venv/bin/python -u scripts/experiments/rule_eval.py --sets outside \
    --dense snowflake/snowflake-arctic-embed-m --label fresh-hybrid \
    --out evals/decision-rule/outside-hybrid.json
PYTHONPATH=src .venv/bin/python -u scripts/experiments/rule_eval.py --sets demo \
    --label demo-keyword --out evals/decision-rule/demo-keyword.json
PYTHONPATH=src .venv/bin/python -u scripts/experiments/rule_eval.py --sets demo \
    --dense snowflake/snowflake-arctic-embed-m --label demo-hybrid \
    --out evals/decision-rule/demo-hybrid.json
python scripts/experiments/rule_check.py evals/decision-rule                # rule check tables
```

Baseline parity checks already run on old data before this file was finalised:

- Demo gateway baseline equals `evals/named-server-cap/main.json` on every set and k:
  heldout 65.0/85.0/100.0, tuned 64.0/76.0/96.0, blind 56.0/76.0/92.0, blind2
  50.0/76.7/86.7, blind3 70.0/83.3/96.7, blind4 75.0/85.0/95.0.
- ToolBench 0–199 keyword baseline through this harness (API servers, gateway path):
  complete@5 35.5, complete@10 45.5, against the recorded planner-only numbers
  35.0 / 48.0. The difference is the gateway path itself (tool screening blocks 2 ToolBench
  tool definitions, the per-server cap, and the API server names feeding ranking); main is
  measured through the same harness in every comparison, so all deltas are like-for-like.

## 4. Decisions

Each of the three features is tested alone and all three together, keyword and hybrid.
Earlier results do not count toward the decision.

- Learned fusion becomes the default (`QUIVER_FUSION=learned`, `rrf` stays available) iff
  the `fusion` condition passes the rule above.
- Request splitting becomes the default (`QUIVER_SPLIT=1`) iff the `split` condition passes.
- The named-server cap becomes the default (`settings.named_server_cap: true`) iff the
  `named_cap` condition passes.
- Each flip is its own PR from main (branch `default-fusion`, `default-split`,
  `default-named-cap`), changes only that default (env default / Settings default /
  config template + tests), updates README benchmark numbers and cards only if the
  README's numbers change, and adds a STATUS.md entry. Nothing is merged; review stops the
  work.
- Every number is reported against main, wins and losses, split by tools needed.

## 5. Coordination with other default changes (Mikey's rule, 2026-12-30)

The hybrid dense default (QUIV-12) is being evaluated concurrently. Before opening each
default-change PR, and again before reporting it ready for merge, check `origin/main` for
any default change that landed meanwhile (the hybrid dense default, or an earlier sibling
flip among fusion / split / named_server_cap). If main moved with a default change, re-run
the affected fresh-data evaluation on the new main with that default active in **both** arms
(baseline and variant) and report the updated numbers before flipping anything.

If more than one feature passes, the later default PR is measured on main that already
includes the earlier flipped default; the `all3` condition measured here plus that re-run
cover the stacking. Each default PR body says so.
