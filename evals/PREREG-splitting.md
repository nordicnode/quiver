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

## Result and decision (2026-12-29)

Frozen variant: variant B as above (`QUIVER_SPLIT=1`), keyword-only, no threshold or other
tuning changed after dev. Raw results: `evals/real-fixes/splitting-main.json` and
`evals/real-fixes/splitting-v1.json` (every number, including complete@k split by tools
needed: 1, 2, 3+).

Dev complete@5 / complete@10 (main → variant):
- restgpt-tmdb 46.3 / 57.4 → 46.3 / 57.4 (0 / 0)
- restgpt-spotify 30.0 / 57.5 → 30.0 / 57.5 (0 / 0)
- taskbench-daily 82.5 / 95.0 → 85.0 / 95.0 (+2.5 / 0)
- ultratool 26.0 / 46.0 → 25.5 / 43.0 (−0.5 / −3.0)
- apigen 75.0 / 81.5 → 74.0 / 81.0 (−1.0 / −0.5)
- demo heldout @3/5/8 70/90/100 → 70/90/100; tuned 68/84/96 → 68/84/96.
Dev sum of complete@5 + complete@10: 597.2 → 594.7 (−2.5). Dev loss causes (observed, not
patched before freeze): comma-separated value fragments ("saturation 80", "2023") become
steps whose top keyword tool is lexical noise and take coverage slots; and when splitting
produces more than `max_intents` (6) fragments, the extra steps push action steps past the
cap (ultratool q53, q74, q78, q192).

Blind complete@5 / complete@10 (main → variant, run once):
| Set | main | variant | Δ |
|---|---|---|---|
| ToolBench 0–199 | 35.0 / 48.0 | 36.5 / 48.0 | +1.5 / 0 |
| ToolBench 200–399 | 28.0 / 39.5 | 29.0 / 38.5 | +1.0 / −1.0 |
| ToolLens | 9.0 / 15.0 | 10.0 / 14.0 | +1.0 / −1.0 |
| ReverseChain | 5.5 / 6.0 | 5.5 / 6.0 | 0 / 0 |
| T-Eval step (50) | 38.0 / 64.0 | 38.0 / 62.0 | 0 / −2.0 |
| AutoTools music | 0.0 / 12.5 | 0.0 / 12.5 | 0 / 0 |
| API-Bank | 38.6 / 43.6 | 38.6 / 43.6 | 0 / 0 |
| AppBench | 50.0 / 65.6 | 50.0 / 65.6 | 0 / 0 |
| Sum | 204.1 / 294.2 | 207.6 / 290.2 | +3.5 / −4.0 |

Summed blind complete@5 + complete@10: 498.3 → 497.8 (−0.5). Demo blind @3/5/8 unchanged:
blind 68/84/92, blind2 60/80/87, blind3 80/93/97, blind4 80/90/95.

Rule check:
- (a) **fails**: summed blind complete@5 + complete@10 is 0.5 lower than main.
- (b) **fails**: T-Eval step drops 2.0 points at @10 (64.0 → 62.0, one request of 50);
  ToolBench 200–399 and ToolLens drop 1.0 at @10.
- (c) **passes**: no demo blind set changes at k=5 or k=8.

**Decision: ships opt-in behind `QUIVER_SPLIT=1`, default off.** Main's behaviour is unchanged
when the flag is not set.

Example check ("read my notes file and remember who the budget owner is", real-server
fixture, keyword): with the flag the fragment stays its own step; its top keyword tool is
`deepwiki__read_wiki_contents`, outside the top 5 of "read my notes file"
(`filesystem__read_file`, `read_multiple_files`, `read_media_file`, `read_text_file`,
`get_file_info`). The loadout still misses `memory__create_entities`/`add_observations`
because the fragment's keyword top is DeepWiki, not memory. Offline real-server suite: 8/12
on both settings.
