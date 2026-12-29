# Pre-registration: learned fusion weights for the planner (written 2026-12-29, before any training or planner code for it)

Origin: the real-server tester reports (§4.2) and `docs/HANDOFF.md` item 1. The planner's search
is already split into evidence features (`Planner._candidates`, `Planner.features`) and a fusion
step (`Planner._search`). The default fusion (`rrf`, `QUIVER_FUSION=rrf`) is fixed-weight rank
fusion: the base ranking, the named-app ranking (weight 1.0, the same as the base), the
task-app ranking (0.25–0.5) and the literal-fit ranking (0.5) each add `w / (20 + rank)`. The
hook `QUIVER_FUSION=learned` reads `src/quiver/data/fusion.json`, which does not exist yet.

Two known defects the change targets:

1. **A fixed rank bonus overtakes a much stronger lexical match.** "cancel tomorrow's standup."
   on the demo fleet with example requests: `calendar__delete_event` is BM25 rank 1 (10.91 vs
   3.11 for `calendar__find_free_time`), but the time-entity bonus (`literal` path) adds
   `0.5 / (20 + rank)` to tools with time parameters, so the RRF plan ranks `list_events`,
   `update_event` and `find_free_time` above `delete_event`.
2. **App affinity weighs as much as the base ranking.** In "search the codebase for TODO
   comments and open a GitHub issue listing them", every GitHub tool gets a second full-weight
   rank vote, so the loadout floods with GitHub tools.

The idea: learn one weight per evidence feature from labelled requests instead of hand-setting
path weights, and let the magnitude of the lexical score count. A learned `app` weight is one
number for one indicator, not a second full-weight ranking; a learned `literal` weight cannot
overturn a much stronger lexical match unless the data says it should.

Groundwork already committed (cfac943): the planner refactor into `_candidates` / `features` /
`_search` and the `QUIVER_FUSION=learned` hook. The default (`rrf`) is unchanged.

## Feature set (exactly `Planner.FEATURES`)

For one search text (the whole task, or one decomposed step), each candidate gets six features:

- `rank`: `20 / (20 + r)` where `r` is its 1-based position in the base ranking
  (`HybridRetriever.search(text, 30)`), else 0. Base ranking is BM25 keyword-only here.
- `lexical`: its BM25 score in `bm25.search(text, 60)` divided by the best BM25 score in that
  search, else 0.
- `app`: 1 if the candidate is in the named-app list (base hits on the server(s) the search
  text names by words or by a value only one app takes, plus up to 5 extra BM25 hits on those
  servers), else 0.
- `task_app`: 1 if the candidate is on a server the rest of the task names, when the search
  text names no app itself, else 0.
- `literal`: 1 if the candidate takes a value found in the search text (`Literals.fit`), else 0.
- `literal_rank`: `20 / (20 + r_fit)` where `r_fit` is its 1-based position in the literal-fit
  ranking, else 0.

Plus an intercept (`bias`), included in the model.

## Candidate and label definition

For every training request (text, needed-tool set), candidate rows are extracted exactly as
the planner scores them at inference:

- Decompose the request into intents with `planner.decompose(task, actions=planner.actions())`
  (signals on, step merging on). For each intent, compute its own app affinity, inherited
  affinity and literal grounding with the same rules as `Planner._plan_main` (including
  `carry_app` and the "claimed app" rule), call `_candidates` and then `features`.
- Also run `_candidates` and `features` for the whole task text with the task's own app
  affinity and literals.
- The candidate set of one search is every key returned by `features`: the base top 30, the
  named-app extras (up to 5), and the literal-fit tools. Searches with no base candidates
  produce no rows.
- Label 1 if the candidate is a needed tool of the request, else 0. For ToolRet, needed tools
  are the request's labelled tool ids mapped to the corpus's qualified keys
  (`scripts/toolret_eval.py`'s `by_q`); for the demo sets, the task's listed tools.

No request is sampled or reweighted: every candidate row of every request in the training sets
enters the fit.

## Training sets (learning only; never scored)

Keyword-only (`HybridRetriever()` with no dense or sparse index), as `realfix_eval.py`:

- **ToolRet dev** (seed 7, offset 0, via `scripts/toolret_eval.py`'s `load`, same corpus
  construction): `restgpt-tmdb` (limit 300 → 54 requests), `restgpt-spotify` (300 → 40),
  `taskbench-daily` (300 → 40), `ultratool` (200), `apigen` (200).
- **Demo dev**: `heldout` (20 tasks) and `tuned` (`quiver.evals.TASKS`, 25 tasks) with example
  requests on (`evals.demo_records_expanded(True)`) and the demo fleet, as `realfix_eval.py`
  runs them.

ToolRet task names verified from `.cache/toolret` parquet files
(`q_restgpt-tmdb`, `q_restgpt-spotify`, `q_taskbench-daily`, `q_ultratool`, `q_apigen`).
ToolRet blind sets and demo blind sets are never used for training or for choosing knobs.

## Model

L2-regularised logistic regression fitted in numpy (Newton/IRLS, deterministic, fixed row
order):

- Score of a candidate: `sigmoid(bias + Σ_f w_f x_f)` = estimated P(candidate is needed).
- Objective: `Σ_i [log(1 + exp(z_i)) − y_i z_i] + (λ / 2) Σ_f w_f²`, over all candidate rows,
  bias unpenalised.
- Output `src/quiver/data/fusion.json`: `{"weights": {"bias": ..., "rank": ..., "lexical": ...,
  "app": ..., "task_app": ..., "literal": ..., "literal_rank": ...}, ...}` plus metadata
  (`l2`, row/positive counts, per-set request counts, feature list, source description).
- `scripts/train_fusion.py` is deterministic and re-runnable: same inputs → same weights.

## Knobs chosen on dev only

- **L2 strength λ** from `{0.1, 1.0, 10.0, 100.0}` (objective above). Chosen on dev: highest
  summed complete@5 + complete@10 over the five ToolRet dev sets with the planner at its
  default settings, keyword-only; ties broken by the larger λ (stronger regularisation).
- The planner's existing `floor` (0.35) and step-gate logic are unchanged. If the sigmoid
  probability scale interacts badly with them on dev, any correction is a dev-only change and
  must be written as an amendment here before the blind run.
- No other knob. No retriever change, no regex or word-list hack, no dense/hybrid fusion.

## Dev verification of the two known defects (before freezing)

1. On the demo fleet with example requests, for `"cancel tomorrow's standup."`, the learned
   fusion must rank `calendar__delete_event` first among candidates (ahead of
   `calendar__find_free_time`, `calendar__list_events`, `calendar__update_event`), i.e. the
   time-entity bonus must no longer beat the much stronger lexical match.
2. The learned weight of `app` must be smaller than the learned weights of the base-ranking
   features (`rank` and `lexical`), i.e. app affinity must not weigh as much as the base
   ranking.

Dev numbers vs main (rrf default at b71c34a) are reported on every dev set: ToolRet
`restgpt-tmdb`, `restgpt-spotify`, `taskbench-daily`, `ultratool`, `apigen` (complete@5/@10,
recall@5/@10, split by number of needed tools) and demo `heldout`, `tuned` (complete@3/5/8).

## Blind sets (run once after freezing, keyword-only)

- **ToolRet blind**, seed 7, keyword-only: `toolbench` requests 0–199 (limit 200, offset 0) and
  requests 200–399 (limit 200, offset 200); `toollens`, `reversechain`, `t-eval-step`,
  `autotools-music`, `apibank`, `appbench` (limit 200, offset 0). Task names verified from
  `.cache/toolret` parquet files.
- **Demo blind**: `blind`, `blind2`, `blind3`, `blind4` through the planner with example
  requests, k = 3, 5, 8.

## Metric

- ToolRet: **complete@5** and **complete@10** (every needed tool in the loadout of size k),
  recall@5/@10 secondary; reported per set and split by number of needed tools in buckets
  `1`, `2`, `3`, `4+` (non-empty buckets). `scripts/experiments/realfix_eval.py` is extended
  with the split (measurement only; same harness for main and learned).
- Demo: **complete@3/@5/@8** (share of tasks where every needed tool is in the top k),
  reported per set and split by number of needed tools (`1`, `2`, `3+`).
- Main's recorded numbers are `evals/real-fixes/main.json` (ToolRet blind) and
  `evals/PREREG-real-server-fixes.md` (demo dev: heldout 70/90/100, tuned 68/84/96). Where no
  recorded number exists (splits, demo dev), main is measured at b71c34a with the same harness
  and settings. Raw numbers are saved under `evals/real-fixes/`.

## Keep/drop rule (from `evals/PREREG-real-server-fixes.md`, applied to the frozen weights)

Ship learned fusion as the default (`QUIVER_FUSION=rrf` stays available) only if all three
hold against main:

- (a) summed blind complete@5 + complete@10 over the ToolRet blind sets is not lower than
  main's;
- (b) no single ToolRet blind set drops more than 1.0 point at @5 or @10;
- (c) no demo blind set drops more than one task at k=5 or k=8.

Otherwise ship it opt-in behind `QUIVER_FUSION=learned` with `rrf` the default. Every number,
wins and losses, is reported either way.

## Amendment 1 (2026-12-29, dev only, before any blind run)

**Probability scale vs the relative `floor`.** The first dev runs with the planner's `floor` at
its default 0.35 showed the learned path's loadouts cut short: on ToolRet dev at k=10 the mean
loadout length fell from 9.6 (rrf) to 5.3 on restgpt-spotify and from 9.8 to 6.4 on
restgpt-tmdb, because sigmoid probabilities fall off much faster than RRF scores (rank 14 of a
list is ~0.7 of the top score in RRF, far less as a probability), so `fill`'s
`s < floor * top` check stopped adding deeper picks. This was predicted in the pre-registration
as the one dev-only correction to make if the probability scale interacted badly with `floor`.

**Correction.** For the learned path the relative floor is disabled (`floor = 0.0` when
`fusion == "learned"`); the `rrf` path keeps `floor = 0.35` unchanged. On dev the learned path
is identical for floors 0, 0.02, 0.05, 0.1 and 0.15 (summed ToolRet dev complete@5 + @10 =
595.7), drops at 0.2 (593.2) and at 0.25 (565.9); 0.0 is chosen (ties broken by the smaller
floor). No other planner logic changed.

**λ selection on dev** (grid `{0.1, 1.0, 10.0, 100.0}`, floor = 0 for learned, summed ToolRet
dev complete@5 + @10): 0.1 → 592.2, 1.0 → 593.7, 10.0 → 594.2, 100.0 → 595.7. **λ = 100 is
chosen.** (For the record, the same grid before the floor correction at λ = 100 scored 536.9
with the default floor 0.35.)

Frozen weights at λ = 100 (59,750 candidate rows, 2,549 positives):

| weight | bias | rank | lexical | app | task_app | literal | literal_rank |
|---|---|---|---|---|---|---|---|
| value | −5.8360 | 2.1607 | 1.8498 | 0.2404 | 0.0691 | 0.1958 | 0.2940 |

**Defect checks on dev (frozen weights, learned path):**

1. `"cancel tomorrow's standup."` on the demo fleet with example requests: learned ranks
   `calendar__delete_event` first (score 0.1269) ahead of `calendar__list_events` (0.0593) and
   `calendar__update_event` (0.0463); the loadout is `delete_event` then `list_events`
   (prerequisite closure). Under rrf the loadout began `list_events, update_event,
   find_free_time, delete_event` — the time-entity bonus no longer beats the much stronger
   lexical match.
2. `app` weight 0.2404 is smaller than both base-ranking weights: `rank` 2.1607 and `lexical`
   1.8498.

**Dev numbers, keyword-only** (main rrf at b71c34a → learned λ=100 floor=0):

| Set | main C@5/C@10 (R@5/R@10) | learned C@5/C@10 (R@5/R@10) |
|---|---|---|
| restgpt-tmdb | 46.3/57.4 (65.1/73.5) | 46.3/57.4 (65.7/73.5) |
| restgpt-spotify | 30.0/57.5 (66.0/82.9) | 30.0/57.5 (66.0/82.9) |
| taskbench-daily | 82.5/95.0 (94.8/98.1) | 82.5/95.0 (94.8/98.1) |
| ultratool | 26.0/46.0 (46.5/65.0) | 25.0/45.0 (45.5/64.7) |
| apigen | 75.0/81.5 (79.4/84.9) | 75.5/81.5 (80.2/84.8) |
| demo heldout @3/5/8 | 70/90/100 | 80/95/100 |
| demo tuned @3/5/8 | 68/84/96 | 64/92/100 |

Frozen for the blind run; blind sets have not been run.

## Blind result and decision (2026-12-29)

One blind run after freezing, keyword-only, with `scripts/experiments/realfix_eval.py` (extended
with need-count splits). Main was re-measured with the same harness in the same session; its
aggregates matched `evals/real-fixes/main.json` on every ToolRet blind set. Raw numbers:
`evals/real-fixes/fusion-main.json`, `fusion-learned.json` (blind) and `fusion-dev-main.json`,
`fusion-dev-learned.json` (dev). `rrf` default unchanged.

### ToolRet blind (complete@5 / @10, main → learned)

| Set | main | learned | Δ @5 / @10 |
|---|---|---|---|
| ToolBench 0–199 | 35.0 / 48.0 | 35.0 / 48.0 | 0 / 0 |
| ToolBench 200–399 | 28.0 / 39.5 | 28.0 / 39.5 | 0 / 0 |
| ToolLens | 9.0 / 15.0 | 9.5 / 15.0 | +0.5 / 0 |
| ReverseChain | 5.5 / 6.0 | 5.5 / 6.0 | 0 / 0 |
| T-Eval step (50) | 38.0 / 64.0 | 38.0 / 66.0 | 0 / +2.0 |
| AutoTools music | 0.0 / 12.5 | 0.0 / 12.5 | 0 / 0 |
| API-Bank | 38.6 / 43.6 | 39.6 / 43.6 | +1.0 / 0 |
| AppBench | 50.0 / 65.6 | 50.0 / 65.6 | 0 / 0 |
| **Sum @5 + @10** | **498.3** | **501.8** | **+3.5** |

Splits by tools needed (1, 2, 3, 4+): no bucket drops on ToolBench, ToolBench 200–399,
ReverseChain, AutoTools music or AppBench; ToolLens 2-tool @5 10.8 → 13.5; T-Eval step 2-tool
@5 100 → 83.3 (one task), 4+ @5 10.5 → 15.8 and @10 36.8 → 42.1; API-Bank 1-tool @5 79.2 →
81.2. Full buckets in the raw JSON.

### Demo blind (complete@3 / @5 / @8; tasks in parentheses)

| Set | main | learned | Δ tasks @5 / @8 |
|---|---|---|---|
| blind (25) | 68 / 84 / 92 | 72 / 84 / 92 | 0 / 0 |
| blind2 (30) | 60 / 80 / 87 | 67 / 83 / 97 | +1 / +3 |
| blind3 (30) | 80 / 93 / 97 | 80 / 87 / 93 | −2 / −1 |
| blind4 (20) | 80 / 90 / 95 | 65 / 75 / 85 | −3 / −2 |

By tools needed: blind4 1-tool 100/100/100 → 92/92/92 (−1 task), 2-tool 57/86/100 →
29/57/86; blind3 1-tool @5 100 → 95 (−1 task), 2-tool 78/89/89 → 78/78/78; blind2 2-tool @3
40 → 53 and 3-tool @5 0 → 50.

### Rule check and decision

- (a) **passes**: summed ToolRet blind complete@5 + complete@10 498.3 → 501.8 (+3.5).
- (b) **passes**: no ToolRet blind set drops at @5 or @10 (largest gain T-Eval +2.0 at @10).
- (c) **fails**: demo blind3 drops 2 tasks at k=5; demo blind4 drops 3 tasks at k=5 and 2 at
  k=8.

**Decision: learned fusion ships opt-in (`QUIVER_FUSION=learned`); `rrf` stays the default.**
Every number is reported above and in the raw JSON; the default path is unchanged.
