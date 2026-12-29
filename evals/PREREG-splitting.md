# Pre-registration: request splitting by retrieval evidence (written 2026-12-29, before any code)

Origin: HANDOFF §4 item 3 and `evals/PREREG-real-server-fixes.md` §2 ("Needs"), where variant B
was chosen on dev against the hand-listed action words (variant A).

## Mechanism (variant B)

`decompose` in `src/quiver/planner.py` splits a request into steps. Today a fragment that
names no catalog action word is merged into the step before it ("…and remember who the budget
owner is"). That can lose a need: when the fragment's tools are not tools of the previous step,
the merged step's ranking is dominated by the previous step's words and the fragment never
gets a step (and a coverage slot) of its own.

Variant B keeps such a fragment as its own step when its top-ranked tool is not among the top
5 tools of the step it would merge into. Otherwise the fragment is a detail of that step and
is merged exactly as before. Fragments that name a catalog action word already stay their own
steps; the rest of `decompose` (punctuation/conjunction splitting, `max_intents`, dedupe) is
unchanged.

Edge cases:
- If the fragment has no keyword hit at all, it has no retrieval evidence of its own and is
  merged as before.
- If the step it would merge into has no keyword hits, the fragment's top tool is not in its
  top 5 and the fragment stays its own step.
- The "step it would merge into" is the current last merged step (including any detail
  fragments already merged into it), which is the text the fragment would be appended to.

## Where it applies

- Through `Planner._plan_main`, when a retriever/catalog is available (the planner always has
  one) and merging is active (`use_signals` and `merge_steps`).
- `decompose(task)` called without a retriever keeps its current behaviour; `decompose(task,
  actions=...)` without a retriever keeps the current action-word-only merging, for callers
  that have no catalog.
- Retrieval evidence is keyword-only BM25 (`retriever.bm25.search`): one call for the
  candidate fragment's top tool (limit 1), and one call per distinct target-step text for its
  top 5 (cached within the `decompose` call). No dense embeddings, no planner fusion, no new
  regex or word lists.
- Toggle: `QUIVER_SPLIT` environment variable read by `Planner`. `QUIVER_SPLIT=1` enables
  variant B, `QUIVER_SPLIT=0` reproduces main's behaviour. Its default is set by the decision
  rule below (on by default if kept; opt-in, default off, otherwise).

## Sets, metric, and what may be tuned where

All runs keyword-only (`--dense none`), same harness as
`evals/PREREG-real-server-fixes.md` (`scripts/experiments/realfix_eval.py`, extended to report
the split by number of tools needed), and main at b71c34a measured on the same harness.

- **Dev** (any knob may be chosen here): ToolRet restgpt-tmdb, restgpt-spotify,
  taskbench-daily (300), ultratool (200), apigen (200); demo `heldout` and `tuned`.
  No threshold search: the top-5 cut is fixed by the prior dev choice of variant B.
- **Blind** (run once per frozen variant, never used to choose): ToolBench seed-7 requests
  0–199 and 200–399; toollens, reversechain, t-eval-step, autotools-music, apibank, appbench
  at limit 200 (seed 7); demo `blind`, `blind2`, `blind3`, `blind4`.
- **Metric:** complete@5 and complete@10 (every needed tool in the top k), overall and split
  by number of tools needed (1, 2, 3+); recall@5/@10 secondary. Demo sets: complete@3/@5/@8
  (the decision rule uses k=5 and k=8).
- Main's recorded blind numbers are in `evals/real-fixes/main.json`; main is measured here
  where no recorded number exists (dev sets) and for the split-by-tools-needed breakdown.
- **Example check (regression check only, not tuned on):** the real-server task "read my notes
  file and remember who the budget owner is" — verify that the fragment stays its own step,
  with its top tool and the previous step's top 5 reported, and report the loadout honestly.

## Decision rule (same as PREREG-real-server-fixes.md)

Keep the frozen variant on by default only if:
- (a) summed ToolRet blind complete@5 + complete@10 over all blind ToolRet sets is not lower
  than main;
- (b) no single ToolRet blind set drops by more than 1.0 point at @5 or @10;
- (c) no demo blind set drops by more than one task at k=5 or k=8.

Otherwise it ships opt-in behind `QUIVER_SPLIT=1` (or is dropped if it has no benefit
anywhere). Every number is reported either way, including losses.
