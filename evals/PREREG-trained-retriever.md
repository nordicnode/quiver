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

Run 2026-12-30 on the GTX 1660 SUPER box with `rule_eval.py --conditions baseline --dense
<model>` (hybrid), both models on the same data dir. Raw:
`evals/trained-retriever/outside-hybrid-{arctic,trained}.json` and
`demo-hybrid-{arctic,trained}.json`. ToolBench 400–1099 and toolace are outside the hybrid
subset (the harness skips catalogs over 4,000 tools), so the fresh hybrid outside set is 22
sets.

### Outside, hybrid, complete@5 / complete@10 (%)

| set | n | arctic-m | trained | Δ @5 / @10 |
|---|---|---|---|---|
| autotools-food | 22 | 50.0 / 63.6 | 50.0 / 63.6 | 0 / 0 |
| autotools-weather | 11 | 9.1 / 90.9 | 0.0 / 72.7 | −9.1 / −18.2 |
| craft-math-algebra | 200 | 74.0 / 80.5 | 72.0 / 79.5 | −2.0 / −1.0 |
| craft-tabmwp | 174 | 33.9 / 45.4 | 31.6 / 44.2 | −2.3 / −1.1 |
| craft-vqa | 200 | 48.0 / 63.5 | 51.5 / 64.5 | +3.5 / +1.0 |
| gorilla-huggingface | 200 | 25.5 / 37.0 | 25.0 / 39.0 | −0.5 / +2.0 |
| gorilla-pytorch | 43 | 44.2 / 55.8 | 46.5 / 53.5 | +2.3 / −2.3 |
| gorilla-tensor | 55 | 50.9 / 63.6 | 50.9 / 70.9 | 0 / +7.3 |
| gpt4tools | 32 | 65.6 / 87.5 | 75.0 / 87.5 | +9.4 / 0 |
| gta | 14 | 35.7 / 64.3 | 21.4 / 78.6 | −14.3 / +14.3 |
| metatool | 200 | 71.5 / 76.5 | 70.5 / 76.5 | −1.0 / 0 |
| mnms | 33 | 30.3 / 45.5 | 39.4 / 63.6 | +9.1 / +18.2 |
| rotbench | 200 | 18.5 / 26.0 | 20.5 / 27.5 | +2.0 / +1.5 |
| t-eval-dialog | 50 | 54.0 / 88.0 | 64.0 / 88.0 | +10.0 / 0 |
| taskbench-huggingface | 23 | 39.1 / 78.3 | 34.8 / 73.9 | −4.3 / −4.3 |
| taskbench-multimedia | 40 | 65.0 / 87.5 | 67.5 / 87.5 | +2.5 / 0 |
| tool-be-honest | 200 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 |
| toolalpaca | 94 | 69.2 / 79.8 | 68.1 / 79.8 | −1.1 / 0 |
| toolbench-sam | 197 | 18.8 / 29.9 | 19.3 / 31.0 | +0.5 / +1.0 |
| toolemu | 38 | 57.9 / 79.0 | 63.2 / 76.3 | +5.3 / −2.6 |
| tooleyes | 95 | 65.3 / 73.7 | 70.5 / 79.0 | +5.3 / +5.3 |
| toolink | 200 | 22.5 / 34.5 | 17.0 / 23.0 | −5.5 / −11.5 |
| **sum complete@5 + complete@10** | | **2299.71** | **2318.86** | **+19.15** |

Sum complete@5 948.94 → 958.70 (+9.76), complete@10 1350.77 → 1360.16 (+9.39). Clean 10-set
subset (never used for any fit or evaluation before): 1025.00 → 1035.90 (+10.90).

- (a) sum improves: **pass** (+19.15).
- (b) no single set drops more than 1.0 point: **fail** — 9 of 22 sets do: autotools-weather
  −9.09 / −18.18 (11 requests), gta −14.28 @5 (14), toolink −5.50 / −11.50,
  taskbench-huggingface −4.35 / −4.35, craft-tabmwp −2.32 / −1.15, gorilla-pytorch −2.32
  @10, craft-math-algebra −2.00 / −1.00, toolemu −2.63 @10, toolalpaca −1.06 @5.

### Demo guard, pooled blind1–5 (135 tasks), hybrid

| | complete@5 | complete@8 |
|---|---|---|
| arctic-m | 75.56 (102/135) | 94.07 (127/135) |
| trained | 72.59 (98/135) | 94.07 (127/135) |
| Δ | −2.96 (4 tasks, within the 3.0-point tolerance) | 0 |

By need class at k=5 (arctic-m → trained): 1 tool 96 % → 96 % (n=55); 2 tools 76 % → 73 %
(n=51); 3 tools 53 % → 41 % (n=17, **−12 points**); 4+ tools 8 % → 8 % (n=12). At k=8: 100 →
98, 90 → 94, 94 → 88, 83 → 83. Per-set complete@3 / @5 / @8 arctic-m → trained: blind
60/84/96 → 60/80/92; blind2 43/83/93 → 50/70/93; blind3 60/80/97 → 67/87/97; blind4
75/85/95 → 70/80/100; blind5 23/50/90 → 23/50/90. Dev (sanity only): heldout 70/80/90 →
60/85/95; tuned 52/76/92 → 64/84/92.

- (c) pooled drop more than 3.0 points: pass (−2.96 at @5, 0 at @8).
- (d) any class drops more than 10.0 points: **fail** — 3-tool tasks at k=5, 53 % → 41 %.

### Decision

**The fine-tuned retriever does not become a default.** The outside sum improves, but (b)
fails on 9 of 22 sets and guard (d) fails on 3-tool tasks at k=5. The default stays
`snowflake/snowflake-arctic-embed-m`. The trained model remains a local, opted-in model
(`QUIVER_DENSE_MODEL=.cache/models/quiver-tool-arctic-s`) and its weights stay out of the
repository (ToolRet-Training states no licence; the base model is Apache-2.0).
