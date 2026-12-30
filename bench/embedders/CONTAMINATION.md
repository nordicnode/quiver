# Contamination check: the two tool-tuned embedders

Checked 2026-12-30, before acting on the numbers in `GPU-RESULTS.md`. Question: did
`opentoolsearch-0.6b` (`ai3inc/opentoolsearch-embed-0.6b`) or `tool-embed-0.6b`
(`Lux1997/Tool-Embed-0.6B`) train on any of the sets we evaluate on: ToolBench 0–399,
ToolBench 400–1099, the 23 fresh ToolRet sets in `evals/PREREG-decision-rule.md`, the
five ToolRet dev sets (`restgpt-tmdb`, `restgpt-spotify`, `taskbench-daily`, `ultratool`,
`apigen`), or Quiver's demo/blind sets.

Method: the HF cards and papers, the authors' code, and a direct check of the training
data against the local ToolRet release (`mangopy/ToolRet-Queries` revision `b8c76ad3`,
`mangopy/ToolRet-Tools` revision `e06c38c7`, `mangopy/ToolRet-Training-20w` revision
`fdf5a317`, already in `~/.cache/huggingface`). For `tool-embed-0.6b` its released
training set (`Lux1997/Tool-REX_train_retriever_50k`, 334 MB) was downloaded and
compared with the eval query text. No GPU work, no model downloads.

## What each model trained on

### `opentoolsearch-0.6b` → `ai3inc/opentoolsearch-embed-0.6b`

HF card (`https://huggingface.co/ai3inc/opentoolsearch-embed-0.6b`), "Training data":

> | Source | Notes |
> | --- | --- |
> | ToolRet-Training (ToolBench, APIGen, ToolACE) | Requests that copy or nearly copy a ToolRet test question were removed. |
> | Toucan-1.5M (real MCP-server tools) | Apache-2.0. Every row that touches an MCP server held out for OTS-MCP-1k was removed. |
> | Machine-translated Korean requests | About 4% of the training groups: Korean versions of Toucan requests (not of any benchmark request). |
>
> No ToolRet test question or test label, and no request or tool of OTS-MCP-1k, was used for training.

Repo `https://github.com/ai3inc/opentoolsearch`, `DEVELOPMENT.md`:

> Training data for the embedder. Public tool-retrieval data only: ToolRet-train with the
> same near-copy filter as above, Toucan-1.5M rows from MCP servers that are not held out
> for OTS-MCP-1k, and a small share (about 4% of the groups) of machine-translated Korean
> requests. No ToolRet test question or label and nothing from OTS-MCP-1k was used.

The filter (`scripts/prep_train.py`) compares every ToolRet-Training-20w row against
`load_all_queries()` — all 35 ToolRet subsets — and removes a row on normalised exact
match, word-set Jaccard ≥ 0.60, or Qwen3-Embedding-0.6B cosine ≥ 0.92 to its nearest test
question. Their report: "**18,422 of 208,826 rows were removed** (1,866 distinct test
questions had a copy in the training set)".

So: question-level **clean on all 35 ToolRet sets by the authors' own filter**, which we
could partially verify (the raw train data does hold copies — 744 ToolBench, 22 APIGen,
2 ToolACE test requests verbatim, all removed by the exact-match rule; we did not re-run
the cosine ≥ 0.92 part). Residual risk: paraphrases below cosine 0.92, and the training
still uses ToolBench/APIGen/ToolACE tool documents, so those three sets stay
**in-distribution at the catalog level**. Toucan-1.5M is MCP-server data outside ToolRet;
we did not check its overlap with our sets (ours are not MCP-derived except possibly
loose tool-name collisions).

### `tool-embed-0.6b` → `Lux1997/Tool-Embed-0.6B`

HF card: empty ("README.md exists but content is empty"). Source: Lu et al., *Tools are
under-documented: Simple Document Expansion Boosts Tool Retrieval* (ICLR 2026),
arXiv:2510.22670, code `https://github.com/EIT-NLP/Tool-REX`. Paper: trained from
`Qwen/Qwen3-Embedding-0.6B` on "about 50k instances for training embedding-based
retrievers" built from its document-expansion pipeline; **no decontamination statement
anywhere** in the paper or repo.

The released training set `Lux1997/Tool-REX_train_retriever_50k` (50,286 rows, 23,888
distinct query strings) is a **~11% subsample of `mangopy/ToolRet-Training-20w`**: every
one of its 23,888 distinct queries is exactly `<instruction> <query>` from a
ToolRet-Training-20w row, with the documents rewritten as Tool-REX expanded profiles. No
filter was applied. It therefore inherits ToolRet-Training-20w's overlap with the test
sets. That raw dataset (which also is what any retriever trained directly on
ToolRet-Training uses) contains verbatim copies of:

- ToolBench 0–399: **277 / 400** (69.3%)
- ToolBench 400–1099: **467 / 700** (66.7%); ToolBench all 1,100: 744; the 200-request
  `toolbench-1k` slice used in `GPU-RESULTS.md`: **129 / 200** (64.5%)
- APIGen: 22 / 1,000
- ToolACE: 2 / 1,000
- every other ToolRet set: 0

and `tool-embed-0.6b`'s own 50k subset keeps:

- ToolBench 0–399: **38 / 400** (9.5%)
- ToolBench 400–1099: **47 / 700** (6.7%); `toolbench-1k`: **14 / 200** (7.0%)
- APIGen: 1 / 1,000; ToolACE: 0 / 200 used (0 / 1,000 full file)
- every other set: 0

Near-copy check with word-set Jaccard ≥ 0.60 over all 208,826 train rows and over the
23,888 unique 50k queries found **no** additional matches on any set (max Jaccard 0.56);
opentoolsearch's 1,866 test questions with "a copy in train" come mostly from their
cosine ≥ 0.92 rule, so semantically near copies beyond the exact ones exist and are
likely inside the 50k too, but are not measured here.

Catalog overlap (gold tool names of each set found among the 441,225 training positive
documents of ToolRet-Training-20w): APIGen 859/862 (100%), ToolACE 527/1,360 (39%),
ToolBench 345/1,632 (21%); all other sets ≤ 8% (mostly generic name collisions such as
`search_events`), and the demo fleet 4/65 are name collisions (`delete_event`, `query`,
`search_events`, `search_files`) with unrelated documents. So ToolBench, APIGen and
ToolACE are in-distribution at catalog level for both models.

## Per-set verdict

`overlap` = test requests (or labelled tools) present in the model's training data;
`clean` = checked against the training data, no overlap; `in-dist` = catalog/layout
in-distribution (same source dataset as training), so the score is not out-of-domain.

| Set (requests evaluated) | tool-embed-0.6b | opentoolsearch-0.6b | catalog in ToolRet-train |
|---|---|---|---|
| ToolBench 0–399 (400) | **overlap** 38/400 exact (+ 14/200 in `toolbench-1k`) | clean (filter) | yes — ToolBench |
| ToolBench 400–1099 (700) | **overlap** 47/700 exact | clean (filter) | yes — ToolBench |
| apigen (1,000 dev) | **overlap** 1/1,000 (raw train 22/1,000) | clean (filter) | yes — APIGen |
| toolace (200 of 1,000) | clean 0/200 used (0/1,000 in the 50k; raw train 2/1,000) | clean (filter) | yes — ToolACE |
| toolbench-sam (197) | clean 0 | clean (filter) | no |
| autotools-food (22) | clean 0 | clean (filter) | no |
| autotools-weather (11) | clean 0 | clean (filter) | no |
| craft-math-algebra (200) | clean 0 | clean (filter) | no |
| craft-tabmwp (174) | clean 0 | clean (filter) | no |
| craft-vqa (200) | clean 0 | clean (filter) | no |
| gorilla-huggingface (200) | clean 0 | clean (filter) | no |
| gorilla-pytorch (43) | clean 0 | clean (filter) | no |
| gorilla-tensor (55) | clean 0 | clean (filter) | no |
| gpt4tools (32) | clean 0 | clean (filter) | no |
| gta (14) | clean 0 | clean (filter) | no |
| metatool (200) | clean 0 | clean (filter) | no |
| mnms (33) | clean 0 | clean (filter) | no |
| rotbench (200) | clean 0 | clean (filter) | no |
| t-eval-dialog (50) | clean 0 | clean (filter) | no |
| taskbench-huggingface (23) | clean 0 | clean (filter) | no |
| taskbench-multimedia (40) | clean 0 | clean (filter) | no |
| tool-be-honest (200) | clean 0 | clean (filter) | no |
| toolalpaca (94) | clean 0 | clean (filter) | no |
| toolemu (38) | clean 0 | clean (filter) | no |
| tooleyes (95) | clean 0 | clean (filter) | no |
| toolink (200) | clean 0 | clean (filter) | no |
| restgpt-tmdb (54 dev) | clean 0 | clean (filter) | no |
| restgpt-spotify (40 dev) | clean 0 | clean (filter) | no |
| taskbench-daily (40 dev) | clean 0 | clean (filter) | no |
| ultratool (300 dev) | clean 0 | clean (filter) | no |
| previously evaluated test sets: toollens, reversechain, t-eval-step, autotools-music, apibank, appbench | clean 0 | clean (filter) | no |
| Quiver demo / blind1–5 / heldout (75 demo requests) | clean 0 exact | clean 0 exact | no |

`clean` for `opentoolsearch-0.6b` rests on the authors' published filter (applied to all
35 ToolRet sets), not on a full re-run here; treat paraphrase-level copies below their
cosine 0.92 threshold as unknown. For `tool-embed-0.6b` it rests on direct measurement
against its released 50k training set (exact and Jaccard ≥ 0.60 near-copy); a semantic
paraphrase that was not word-overlapping could still be present in the raw
ToolRet-Training-20w rows and thus in the 50k.

## What this means for `GPU-RESULTS.md`

- **`toolbench-1k` is contaminated for `tool-embed-0.6b`**: 7% of its 200 requests
  (14/200) are in its training set verbatim and its catalog is ToolBench's (only 21% of
  gold tool names in raw training positives, but the tool documents are from the same
  source). Its 72.5 / 86.5 on `toolbench-1k` and its 78.5 / 89.5 `-toolinst` row are
  in-distribution scores and must not be read as held-out. The other four ToolRet columns
  (tmdb, spotify, taskbench-daily, ultratool) are clean at both request and catalog
  level, as are the demo sets — the honest evidence for it is the macro over those four
  (`tool-embed-0.6b` 50.2/65.9 including toolbench-1k; without toolbench-1k its
  complete@5 on the four clean sets: tmdb 25.9, spotify 35.0, taskbench-daily 80.0,
  ultratool 37.7 → mean 44.6 @5 vs 50.2 with toolbench-1k).
- **`opentoolsearch-0.6b`** passes its own decontamination filter on all ToolRet
  questions, but its training still includes ToolBench, APIGen and ToolACE catalogs, so
  `toolbench-1k` is in-distribution for it too (compare its 71.0 / 86.5). Weight the
  four clean sets + demo sets: complete@5 on tmdb 38.9, spotify 32.5, taskbench-daily
  87.5, ultratool 44.0 → mean 50.7 @5 (54.8 with toolbench-1k). Its lead over
  `qwen3-0.6b` on `ultratool` (44.0 / 64.3 vs 34.7 / 51.3) survives — that set has no
  training overlap for either model.
- **ToolBench 0–399 vs 400–1099**: the "fresh" 700-request slice is as contaminated as
  the old 0–399 slice in the raw ToolRet training data (~67% vs ~69% verbatim copies), so
  for any retriever trained on `ToolRet-Training-20w` without a near-copy filter neither
  ToolBench slice is held out. This matters for the retriever training work already
  reported (the trained arctic-s model trained on the 24k sample of this data): its
  ToolBench numbers carry the same caveat.
- **Recommendation carried over**: the four clean ToolRet tasks (`restgpt-tmdb`,
  `restgpt-spotify`, `taskbench-daily`, `ultratool`) and the demo sets are the sets to
  judge the tool-tuned 0.6B models on. Mean complete@5 / complete@10 over just those
  four clean tasks: opentoolsearch-0.6b 50.7 / 69.0, tool-embed-0.6b 44.6 / 60.7,
  tool-embed-0.6b-toolinst 42.4 / 59.6, qwen3-0.6b 37.6 / 56.1, bge-small 31.8 / 48.5,
  arctic-m 29.4 / 44.8. `opentoolsearch-0.6b` still leads on the clean sets, and the
  ToolBench numbers of all models should be reported as in-distribution.
