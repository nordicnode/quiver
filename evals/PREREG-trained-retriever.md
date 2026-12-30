# Pre-registration: the fine-tuned retriever (HANDOFF item 7) on the fresh outside sets

Written 2026-12-30, **after** `scripts/train_retriever.py eval` had been run on the dev sets,
ToolBench 0–199 and the demo `blind` set (numbers in "Already seen" below), and **before**
the fresh-data evaluation. The candidate is a model (weights, kept in `.cache/`, never
committed), not a code change. The decision rule and the fresh sets are the ones fixed in
`evals/PREREG-decision-rule.md` (PR #10); nothing here changes them.

## Candidate

`scripts/train_retriever.py` defaults: `Snowflake/snowflake-arctic-embed-s`
(`e596f507467533e48a2e17c007f0e1dacc837b33`) fine-tuned on the default 24,000-request sample
of ToolRet-Training (`mangopy/ToolRet-Training-20w@fdf5a317…`; 23,500 train + 500 val rows
after the leakage filter; 734 steps, batch 32 requests, 3 BM25 hard negatives, lr 3e-5 with
6 % warm-up and linear decay, temperature 0.05, 1 epoch, queries ≤ 128 and tools ≤ 160
tokens, fp32, gradient checkpointing on, seed 13). Trained in 998 s on a GTX 1660 SUPER
(1.33 s/step, loss 0.31–0.79, no NaNs). Exported to ONNX (`max |quiver loader − torch| =
2.31e-07`), loaded by Quiver through fastembed as a local model from
`.cache/models/quiver-tool-arctic-s` (`QUIVER_DENSE_MODEL` / `settings.dense.model`).

Baseline: `snowflake/snowflake-arctic-embed-m`, the current default dense model.

## Evaluation

Through the decision-rule harness (`scripts/experiments/rule_eval.py --conditions baseline`,
main's defaults for fusion / splitting / named-server cap) in **hybrid** mode
(`--dense <model>`; the dense extra is installed, so a user with the model configured gets
this path):

- **Outside** (decides): `--sets outside --dense <model>` — ToolBench requests 400–1099 and
  the 23 never-evaluated ToolRet sets (200 requests each at seed 7, or all if fewer).
  `toolbench` and `toolace` are excluded from hybrid mode by the harness (catalogs over
  4,000 tools), so the hybrid subset is 22 sets. Keyword mode cannot differ between the two
  models and is not re-run.
- **Demo guard** (blocks only): `--sets demo --dense <model>` — pooled blind1–5 (135 tasks),
  complete@5 and @8, and the class (number of tools needed) breakdown.

Raw output: `evals/trained-retriever/outside-hybrid-{trained,arctic}.json`,
`evals/trained-retriever/demo-hybrid-{trained,arctic}.json`; summary in the section at the
bottom, added after the run.

## Rule (AGENTS.md, fixed in `evals/PREREG-decision-rule.md` before this run)

The candidate becomes a default when, against the baseline:

- (a) the sum over the fresh outside sets of `complete@5 + complete@10` is strictly higher,
  and
- (b) no single outside set is more than 1.0 point lower at k = 5 or k = 10;

and the demo guard does not block it:

- (c) the pooled blind1–5 complete@5 or complete@8 is not more than 3.0 points lower, and
- (d) no need-class (1, 2, 3, 4 tools) complete@5 or complete@8 is more than 10.0 points lower.

Tolerances are not adjusted after the run.

## Already seen (disclosed; not fresh evidence)

`scripts/train_retriever.py eval` (raw: `.cache/models/quiver-tool-arctic-s/results.json`),
Quiver hybrid planner complete@5 / complete@10, trained vs arctic-embed-m:
restgpt-tmdb 42.6 / 61.1 vs 44.4 / 61.1; restgpt-spotify 30.0 / 57.5 vs 37.5 / 55.0;
taskbench-daily 82.5 / 100.0 vs 77.5 / 95.0; ultratool 29.5 / 51.5 vs 24.5 / 46.5; apigen
86.0 / 92.5 vs 85.0 / 90.5; ToolBench 0–199 (13,862 tools) 43.0 / 56.0 vs 34.5 / 45.5;
demo `blind` complete@8 92.0 % vs 96.0 % (25 tasks); `heldout_dev` complete@8 95.0 % vs
90.0 %. Dense only: ToolBench 0–199 38.5 / 48.0 vs 24.5 / 31.5. On these the model wins on
the dev sum and on ToolBench 0–199 and loses 1 task on `blind`.

## Training/evaluation overlap (measured before this run)

Of the 13,862 tools in the ToolBench evaluation corpus, **8,450 (61.0 %)** have the same
normalised name and description as a tool in the 24,000-request training sample (6,732 of
them were gold tools of some training request; the rest appeared only as BM25 hard
negatives). No gold tool of the 200 sampled ToolBench 0–199 requests is among them (the
leakage filter removes any training row whose gold tool is a gold tool of any evaluation
request), and none of the 200 request texts matches a training request (exact, or trigram
Jaccard ≥ 0.5). A larger pool (9,084 ToolBench-source tools, 65.6 % of the corpus) feeds a
full-data run. The ToolBench numbers after this one can therefore be read as "same tool
catalogue, unseen answers and requests"; the 10 clean never-evaluated sets, which share no
tools with the training data, are the check on unseen catalogues.

## Result (added after the run)
