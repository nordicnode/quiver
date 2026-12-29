# Pre-registration: the usage lane (written 2026-12-29, before any code for it)

**Idea.** Requests that led to tool calls are kept as their own small search index (one
document per past request, labelled with the *set* of tools it led to). A new request is
scored against that index; the tools of similar past requests become per-tool evidence; the
evidence is turned into a probability by a calibration fitted **on the logs only**; and it is
fused with the main ranking by the probability ranking principle. When no past request
resembles the new one, every lane probability is ~0 and the ranking is exactly main's.

Background: `quiver-inventions.md` idea #1. Pasting logged requests into tool text gave
complete@5 25.4% → 68.1% on ToolBench test requests whose tools were all seen in the logs,
but 33.2% → 27.5% on those needing a never-used tool. This design exists to keep the first
and lose the second.

## Data (all ToolRet, keyword mode `--dense none`, CPU only, no model downloads)

- **Logs**: ToolBench `q_toolbench.parquet` (1100 rows), shuffled with `random.Random(7)`
  exactly as `scripts/toolret_eval.py` does; logs = rows **400–1099** (700 requests, each with
  its labelled tool set as "the tools it led to").
- **Blind test**: the same order, rows **0–399** (`--offset 0 --limit 400`). Corpus = the
  harness's usual corpus for those 400 requests (all tools of the needed tools' APIs, ~25k).
  Reported split into **seen** (every needed tool appears in some log's tool set) and
  **unseen** (at least one needed tool never appears in the logs), plus all 400.
- **No-log blind sets** (lane has nothing, must be unchanged): toollens, reversechain,
  t-eval-step, autotools-music, apibank, appbench, `--limit 200`, seed 7.
- **Demo blind sets**: blind, blind2, blind3, blind4 (`quiver eval`-style, keyword, k=3/5/8),
  run through a planner with an empty usage store and the lane on.

## What may be tuned, and how

Only by cross-validation **inside the 700 logs** (5 folds; the lane and its calibration are
fitted on 4 folds, the fused planner is scored on the 5th, complete@5 + complete@10 summed).
The test slice is not looked at until the settings below are frozen and written here.

Choices CV may make:
- neighbours used per request m ∈ {5, 10, 20};
- per-tool evidence feature: `max` (best similarity of a past request that used the tool) or
  `noisy-or` (1 − Π(1 − sim) over past requests that used it).

Fixed by design (not tuned): BM25 k1=1.2, b=0.75 over past requests; similarity = BM25 score
divided by the request's self-match score, clipped to [0, 1]; calibration = isotonic
regression (pool-adjacent-violators) of "tool was needed" on the feature, using leave-one-out
over the logs, smoothed with 2 pseudo-counts toward the base rate; main ranking's
probability at each rank = its precision at that rank on the logs (same budget), made
non-increasing; fusion = sort by 1 − (1 − q_rank)(1 − p_lane), ties broken by main rank;
lane off below 20 logged requests.

## Production integration (no extra tuning)

`UsageStore` already records (request → tools called) in its `learned` table. The lane reads
those pairs grouped by request, refits its calibration lazily when the log grows, and
replaces the old fixed Jaccard ≥ 0.34 "learned" injection in `Planner.plan` when on.
A seed loader imports a public JSONL log (`{"query": ..., "tools": [...]}`) for evaluation.

## Metric and decision rule

complete@5 and complete@10 (every needed tool in the first k), recall as secondary. Every
number is reported against main, win or lose.

**Ship (default on) only if** the ToolBench *seen* split improves at @5 and @10, **and** the
*unseen* split, the six no-log ToolRet sets and the demo blind sets each drop by no more than
1 point at @5 and at @10 (demo sets: at k=5 and k=8). Otherwise it ships default off behind
`QUIVER_USAGE_LANE=1`.

## Amendment 1 (2026-12-29 13:05 PT, before any CV or test run; main's plans were still being cached)

Following a literature note (Next Basket Reality Check, TOIS 2023; TIFU-KNN, SIGIR 2020), two
more candidates join the **CV inside the logs** (same folds, same score); nothing else changes:
- feature `vote`: similarity-weighted vote share, Σ sim over neighbours that used the tool ÷
  Σ sim over all neighbours (TIFU-KNN-style kNN vote), calibrated the same way;
- fusion `slots-s`, s ∈ {1, 2}: the repeat/explore framing with reserved slots, i.e. the lane's
  top-s tools (by calibrated p, whenever any past request resembles the new one) take the first
  s slots and main fills the rest, versus the default probability-ranking fusion `prp`.
The variant with the best CV complete@5 + complete@10 is frozen and run once on the test slice;
the other fusion's test numbers are reported too, as a comparison only.

## Frozen before the blind run (2026-12-29, from CV inside the logs only; raw: `evals/usage-lane/cv.txt`)

5-fold CV over the 700 logged requests, complete@5 / @10, main = 30.1 / 40.3:
- best: **m=20, feature `max`, fusion `prp`: 37.9 / 49.0 (+16.4 summed)**; m=10 max prp
  37.9 / 48.7; every `prp` variant gained +10.0 to +16.4.
- reserved slots were far behind: best `slots-2` (m=20, `vote` or `noisy-or`) +3.7 summed, and
  every `slots` variant *lowered* complete@5 (26.9–29.7 vs 30.1).
Frozen: `UsageLane(neighbours=20, feature="max", fusion="prp")` (now the defaults). Comparison
reported alongside: m=20 `vote` `slots-2`. Note: all 700 logged requests' tools are in the
ToolBench test corpus (13,862 tools, not the ~25k guessed above).
