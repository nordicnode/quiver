# Quiver status report

Living report, updated as work lands. Newest first.

## 2026-12-30: Contamination check of the tool-tuned embedders (docs only)

- `bench/embedders/CONTAMINATION.md`: per-set clean / overlapping verdicts for
  `opentoolsearch-0.6b` (`ai3inc/opentoolsearch-embed-0.6b`) and `tool-embed-0.6b`
  (`Lux1997/Tool-Embed-0.6B`) against all 35 ToolRet sets and the demo sets.
- `opentoolsearch-0.6b` trained on ToolRet-Training with the authors' near-copy filter
  against all 35 ToolRet sets (their report: 18,422 of 208,826 rows removed, 1,866 test
  questions had a copy in train). `tool-embed-0.6b` trained on a 50k-row subsample of the
  raw, unfiltered ToolRet-Training-20w: 14/200 requests of `toolbench-1k`, 38/400 of
  ToolBench 0–399, 47/700 of ToolBench 400–1099 and 1/1,000 of apigen are verbatim
  training rows; no copies of the other 31 ToolRet sets or the demo sets.
- Consequence for `bench/embedders/GPU-RESULTS.md`: `toolbench-1k` is contaminated for
  `tool-embed-0.6b` and in-distribution for `opentoolsearch-0.6b`; use the four clean
  ToolRet tasks (tmdb, spotify, taskbench-daily, ultratool) and the demo sets to judge
  the tool-tuned models. Clean-set mean complete@5 / @10: opentoolsearch 50.7 / 69.0,
  tool-embed 44.6 / 60.7, qwen3-0.6b 37.6 / 56.1, arctic-m 29.4 / 44.8. No defaults changed.

## 2026-12-30: Size-aware default decision rule (design only, no default changed)

- Added `docs/DECISION-RULE.md`: a paired bootstrap per outside set (paired per-request
  complete@k differences, B = 10,000 resamples within each set, 95% percentile interval,
  fixed seed) plus the pooled summed complete@5 + complete@10 whose interval lower bound
  must exceed 0; a set blocks only when its interval's Bonferroni-adjusted upper bound is
  below -1.0 pp. Demo guard unchanged.
- Implemented in `scripts/experiments/size_aware.py`, wired into
  `scripts/experiments/rule_check.py`; tests in `tests/test_size_aware_rule.py`, synthetic
  demo in `scripts/experiments/size_aware_demo.py`. `numpy>=1.26` added to the `dev` extra.
- AGENTS.md and docs/HANDOFF.md §5 updated. The rule applies to future decisions only;
  the already-seen fusion / split / named_cap results are not re-decided under it.
- Runtime: 0.67 s per condition vs baseline on the 24 fresh outside sets (3,221 requests,
  k = 5/10, 10,000 resamples, one CPU core).

## 2026-12-30: GPU retriever training + embedder comparison (HANDOFF item 7)

**Done**
- Python 3.12 venv with CUDA torch (2.14.1+cu126) on the GTX 1660 SUPER; `scripts/train_retriever.py all`
  (default 24,000-request sample): arctic-embed-s fine-tuned in 998 s (734 steps, batch 32,
  1 epoch), exported to ONNX, evaluated against arctic-embed-m. Weights stay in `.cache/`
  (ToolRet-Training states no licence; the base model is Apache-2.0): none are committed.
- `bench/embedders/common.py`: `doc_text(r)` — the `examples=` keyword was removed from
  `quiver.retrieval.dense.doc_text` before the bench landed, so `run_gpu.sh` crashed before
  any set. GPU bench (`EVAL_DEVICE=cuda`, fp16): 6 embedders measured; `nomic-v1.5-Q` fails
  to load on transformers 5 (`NomicBertModel.get_extended_attention_mask`); `toolbench-14k`
  for arctic-m and bge-small only (24.5/31.5, 25.5/33.5). Write-up: `bench/embedders/GPU-RESULTS.md`.
- `evals/PREREG-trained-retriever.md` plus the fresh run of the decision-rule harness
  (`scripts/experiments/rule_eval.py --conditions baseline --dense <model>`, hybrid) for the
  trained model vs arctic-m on the 22 fresh hybrid outside sets and pooled blind1–5; raw in
  `evals/trained-retriever/`.

**Numbers vs main** (complete@5 / complete@10 unless noted)
- Trained vs arctic-m, fresh outside hybrid sets: sum 2299.71 → 2318.86 (+19.15), but 9 of
  22 sets drop more than 1 point (toolink −5.5/−11.5, gta −14.3 @5, autotools-weather
  −9.1/−18.2, taskbench-huggingface −4.3/−4.3, craft-tabmwp −2.3/−1.1, gorilla-pytorch
  −2.3 @10, craft-math-algebra −2.0/−1.0, toolemu −2.6 @10, toolalpaca −1.1 @5).
- Pooled blind1–5 (135 tasks, hybrid) complete@5 / @8: 75.56 / 94.07 → 72.59 / 94.07
  (−2.96 / 0); 3-tool class @5 53 → 41 % (−12 points).
- `train_retriever.py eval` (already seen, dev/heldout/blind): dev sum +1.7 @5 / +14.5 @10;
  ToolBench 0–199 43.0/56.0 vs 34.5/45.5; blind complete@8 92.0 vs 96.0 (25 tasks);
  heldout_dev 95.0 vs 90.0. Overlap: 61 % of the 13,862-tool ToolBench eval corpus is in the
  24k training sample (0 of the 200 eval requests' gold tools, 0 query matches).
- GPU dense-only embedders, macro complete@5 / @10: arctic-m 32.3 / 46.9, bge-small 34.4 /
  49.9, qwen3-0.6b 43.1 / 60.1, opentoolsearch-0.6b 54.8 / 72.5, tool-embed-0.6b 50.2 /
  65.9, tool-embed-0.6b-toolinst 49.6 / 65.6 (both tool-tuned models were trained on
  ToolRet-Training, so ToolBench is in-distribution for them). GPU batch-1 query latency
  p50 / p95: arctic-m 18 / 27 ms, bge-small 10 / 13 ms, the 0.6B models 135–142 / 157–165 ms.

**Decision:** default search model unchanged (`snowflake/snowflake-arctic-embed-m`): the
outside rule fails (b) and the demo guard fails (d). The trained model stays an opt-in local
model (`QUIVER_DENSE_MODEL`); a full-data (`--n 0`) run was not started.
## 2026-12-30: hybrid (`auto`) as the dense default — evaluated, not adopted (negative result)

**Done**
- Pre-registered `evals/PREREG-hybrid-default.md` (written and committed before any run):
  keyword vs hybrid (`snowflake/snowflake-arctic-embed-m` via fastembed, CPU) on the five
  ToolRet dev sets, the eight blind ToolRet sets (ToolBench 0–199 and 200–399 at all 13,862
  tools, ToolLens, ReverseChain, T-Eval step, AutoTools music, API-Bank, AppBench) and the
  six demo sets, complete@5/@10 (demo @3/@5/@8), split by number of tools needed.
- `scripts/experiments/realfix_eval.py`: exact complete counts, per-request details, one
  index per identical corpus, a chunked SQLite vector cache for the dense embedder (a
  13,862-tool ToolBench embedding resumes after interruption) and a flush after every set;
  scoring and loadouts unchanged (keyword output byte-identical to the earlier run).
- Raw numbers: `evals/hybrid-default/keyword.json`, `hybrid.json`; rule check and tables in
  the pre-registration. Re-run on main `77e7982` (PR #9); identical to `f214389`. The
  `quiver eval` resolver path gives the same demo complete@k as the runner.
- No default changes. `settings.dense.backend` stays `none` (keyword); `auto` / `fastembed`
  and the `dense` extra remain opt-in (PR #2's resolver and vector-cache fix unchanged).

**Numbers vs main (keyword → hybrid, complete@5 / complete@10)**
- ToolRet blind sum @5+@10: 498.3 → 541.2 (+42.9). ToolBench 0–199 35.0/48.0 → 34.5/45.5
  (−0.5 / −2.5); ToolBench 200–399 28.0/39.5 → 31.0/44.0 (+3.0 / +4.5); ToolLens 9.0/15.0
  → 9.5/14.5 (+0.5 / −0.5); ReverseChain 5.5/6.0 → 6.0/9.0 (+0.5 / +3.0); T-Eval step
  38.0/64.0 → 38.0/64.0; AutoTools music 0.0/12.5 → 0.0/3.1 (0 / −9.4); API-Bank 38.6/43.6
  → 41.6/50.5 (+3.0 / +6.9); AppBench 50.0/65.6 → 62.5/87.5 (+12.5 / +21.9).
- Dev: tmdb 46.3/57.4 → 44.4/61.1; spotify 30.0/57.5 → 37.5/55.0; taskbench-daily
  82.5/95.0 → 77.5/95.0; ultratool 26.0/46.0 → 24.5/46.5; apigen 75.0/81.5 → 85.0/90.5.
- Demo blind complete@5/@8 (tasks): 21/23 → 22/24; blind2 24/26 → 26/28; blind3 28/29 →
  28/29; blind4 18/19 → 18/19. Pooled blind–blind4: 86.7% → 89.5% @5, 92.4% → 95.2% @8.

**Decision:** the pre-registered rule fails (b) — two blind sets drop more than 1.0 point at
@10 (ToolBench 0–199 −2.5, AutoTools music −9.4) — and the new outside rule fails the same
single-set clause (outside sum +42.9; pooled demo guard passes, +2.86 pts at @5 and @8).
Keyword stays the default; `auto` stays opt-in.

## 2026-12-30: realistic demo schemas + learned grounding re-test (HANDOFF item 9, still opt-in)

**Done**
- The demo fleet's schemas now declare realistic value metadata (`examples`, `default`,
  `enum`, `format`) for the parameters requests carry (paths, files, repos, branches, URLs,
  channels, thread timestamps, Jira keys, ISO dates/times, emails, IDs, images, ports), the
  way real MCP servers declare them; the keyword index and prompts do not read it, and the
  default regex eval numbers are unchanged.
- Learned grounding: the amendment-1 "named values must be value-like" rule is now also
  enforced when a parameter declares plain-word examples ("project root", "release branch"
  no longer ground); found on demo dev, kept.
- Pre-registration and results: `evals/PREREG-grounding-default.md`; raw numbers in
  `evals/real-fixes/grounding-default-learned.json` and `grounding-default-regex.json`.

**Numbers vs main (keyword-only)**
- ToolRet blind complete@5/@10: ToolBench 0–199 35.0/48.0 → 37.0/47.5; ToolBench 200–399
  28.0/39.5 → 29.0/39.0; ToolLens 9.0/15.0 → 10.5/16.0; ReverseChain 5.5/6.0 → 5.5/7.0;
  T-Eval step 38.0/64.0 → 36.0/64.0; AutoTools music, API-Bank, AppBench identical. Sum
  @5+@10 498.3 → 501.8 (+3.5).
- Demo blind complete@3/5/8: blind 68/84/92 → 76/88/92; blind2 60/80/87 → 63/87/93; blind3
  80/93/97 → 63/87/93 (−2 tasks at k=5); blind4 80/90/95 → 75/85/90 (−1 task at k=5, −1 at
  k=8).

**Decision:** rule (b) fails (T-Eval step −2.0 at @5) and rule (c) fails (blind3), so
learned grounding stays opt-in behind `QUIVER_GROUNDING=learned`; the regex default is
unchanged.

## 2026-12-30: default decision rule and fresh re-test of the three opt-in features (prereg)

**Done**
- **New default rule** (owner's rule) in `AGENTS.md` and `docs/HANDOFF.md` §5. Outside
  benchmarks decide: a change can become a default when the summed complete@5 +
  complete@10 across the held-out ToolRet sets improves and no single outside set drops by
  more than 1 point at either k. The demo blind sets are a regression guard only: pool all
  of them and block a default only if the pooled set drops by more than 3% of tasks at
  k=5 or k=8, or any single task class collapses (for example the 1-tool bucket).
  Tolerances are written in the pre-registration before any run and never adjusted after.
- **Fresh confirmation data**, prepared and committed before any run:
  `evals/PREREG-decision-rule.md` lists ToolBench requests 400–1099 (seed 7; the usage-lane
  log slice, never a test slice for these features, run with the usage lane unseeded - an
  empty usage store) and the 23 ToolRet test sets never evaluated on before
  (`autotools-food`, `autotools-weather`, `craft-math-algebra`, `craft-tabmwp`, `craft-vqa`,
  `gorilla-huggingface`, `gorilla-pytorch`, `gorilla-tensor`, `gpt4tools`, `gta`, `metatool`,
  `mnms`, `rotbench`, `t-eval-dialog`, `taskbench-huggingface`, `taskbench-multimedia`,
  `tool-be-honest`, `toolace`, `toolalpaca`, `toolbench-sam`, `toolemu`, `tooleyes`,
  `toolink`). New demo blind set `src/quiver/evals_blind5.py`: 30 tasks, 10 each of 2-, 3-
  and 4-tool tasks, written before any run.
- **Harness** `scripts/experiments/rule_eval.py` measures all five conditions (`baseline`
  main defaults, `fusion` = `QUIVER_FUSION=learned`, `split` = `QUIVER_SPLIT=1`,
  `named_cap` = `settings.named_server_cap: true`, `all3`) through `Gateway.find` (planner +
  per-server cap), keyword and hybrid; `scripts/experiments/rule_check.py` applies the rule.
  Baseline parity verified on old data: demo gateway baseline identical to
  `evals/named-server-cap/main.json`; ToolBench 0–199 keyword gateway baseline 35.5/45.5
  against the recorded planner-only 35.0/48.0.
- Tests: `tests/test_decision_rule_data.py` (blind5: 30 tasks, 10/10/10, demo tools only).
- Decisions and numbers follow in the next entries once the pre-registered runs finish.

## 2026-12-30: proxy error fault types (HANDOFF item 8)

**Done**
- `src/quiver/faults.py`: stable fault taxonomy for proxy errors — `request`, `no_upstream`,
  `route`, `guard`, `upstream_timeout`, `upstream_rate_limit`, `upstream_error`,
  `circuit_open`, `stream_interrupted`, `quiver_internal` — with `retryable`, a sanitised
  `upstream` (no credentials or query string) and `attempts` (retries, fallbacks and output-cap
  probes counted). Provider error `type` is mapped sensibly per wire format.
- Every error response from the proxy app (HTTP errors from `_error_response` and
  `_client_error`, 404/405 route errors, guard refusals, internal failures) and every
  mid-stream error event (Anthropic `error` event, OpenAI error chunk + `[DONE]`) carries a
  top-level `quiver` object beside the valid Anthropic/OpenAI error envelope. Upstream 4xx
  bodies are kept with their fields and extras, with the `quiver` object added; an internal
  fault sends a fixed message instead of the exception text. Mid-stream error events keep the
  provider's own error type when the upstream sent one.
- `UpstreamError` gains `fault` and `attempts`; retries, router fallbacks and cap-field probes
  accumulate attempts; `str(UpstreamError)` shows the sanitised upstream URL only.
- Provider stream error events keep their class: `rate_limit_error` / `rate_limit_exceeded` /
  `slow_down` become `rate_limit` (fault `upstream_rate_limit`, HTTP 429, retryable), server
  errors stay retryable `upstream_error`, and only other stream errors are request faults.
- Tests: `tests/test_faults.py` (17: each fault class in both wire formats via the ASGI app,
  mid-stream stream-interrupted/upstream-error/quiver-internal events in both formats, stream
  rate-limit events before and after output, redaction of credentials/query strings, timeout
  mapping, provider type mapping). 317 tests pass, ruff clean. No retrieval change; no blind
  run.

## 2026-12-29: query-aware tool-result trimming in the proxy (HANDOFF item 8a, opt-in)

**Done**
- `src/quiver/tooltrim.py` trims oversized tool-result text in the conversation history
  before the proxy forwards a request upstream, for both wire formats: `tool_result` blocks
  in user messages (`/v1/messages`) and `role: "tool"` messages (`/v1/chat/completions`).
  Only tool-result text is touched; text messages, assistant messages and results under the
  budget pass through unchanged. **Opt-in (default off)** so the default path is byte-identical
  to main.
- Query-aware and principled, no word lists: each result is trimmed relative to the latest
  user text *before* it. Lines / JSON list items / JSON dict fields / whitespace chunks of a
  huge single line are scored by IDF-weighted overlap of the query tokens (the `quiver.text`
  tokenizer) and chosen to fit the budget with head and tail anchors. JSON output stays valid
  JSON (`_quiver_trimmed` root marker plus per-list/dict omission markers); text gaps get an
  inline marker that names the total, e.g. `[quiver: tool result trimmed; 194 of 400 lines
  (10,160 chars) omitted; 21,089 chars original, budget 1,200]`. Lists say `K of N items
  omitted`, chunks `K of N chunks (M chars) omitted`, dict fields `K of N fields omitted`,
  so count questions remain answerable. Output never exceeds the budget (markers included).
- Deterministic and prompt-cache-safe: the query is the user text before the result (later
  turns do not change earlier bytes), trimming happens on the outgoing copy only, the
  client's history is never mutated, and the pinned-mode ledger keys and replays from the
  client's original messages, so replay stays byte-for-byte identical.
- Configurable: `--trim-tool-results` / `--no-trim-tool-results`, `--tool-result-budget-chars
  N`, else `proxy.trim_tool_results` (default false) and `proxy.tool_result_budget_chars`
  (default 8000) in `quiver.yaml`. `/quiver/stats` gains `tool_results_trimmed` and
  `tool_result_chars_saved`. Streamed requests get the same trimmed history.
- Review round 1 fixes: quadratic neighbour scan replaced with set membership and prefix
  sums; deeply nested JSON falls back to text trimming (`RecursionError` caught, depth bound
  24); zero-budget text parts are omitted within the shared budget.
- Tests: `tests/test_proxy_trim.py` (23: both formats, streaming, pinned byte-identical replay
  and prefix chain, marker correctness and totals, no-op below budget and when off, default
  leaves history bytes unchanged, query relevance and isolation, omitted-secret canary,
  config/CLI, fixture savings, answer survival through the proxy) and
  `tests/realistic_payloads.py` (JSON API response, log dump, HTML page, CSV table;
  deterministic). 320+ tests pass, ruff clean. Docs: HOW-IT-WORKS (Tool-result trimming,
  opt-in), CONFIGURATION (proxy settings and flags), `evals/PREREG-tool-trim.md` (accuracy
  gate for any default flip).

**Numbers on the realistic fixtures (default budget 8000 chars; tokens estimated as chars/4)**

| Payload | Before | After | Saved | Tokens before → after |
|---|---|---|---|---|
| JSON API response (140 orders) | 129,453 chars | 7,648 | 94.1% | ~32,364 → ~1,912 |
| Log dump (1,400 lines) | 143,061 chars | 7,954 | 94.4% | ~35,766 → ~1,989 |
| HTML help center | 86,059 chars | 3,991 | 95.4% | ~21,515 → ~998 |
| CSV table (520 rows) | 42,231 chars | 7,906 | 81.3% | ~10,558 → ~1,977 |
| **Total** | **400,804 chars** | **27,499** | **93.1%** | **~100,201 → ~6,875** |

At a 4,000-char budget the total is 13,518 chars (96.6% saved). Fixture-level answer check:
4/4 payloads answer the query correctly from both the untrimmed and the trimmed result at
the default budget, and a follow-up turn still succeeds. Main forwards these 400,804 chars
untouched; with the feature off (the default) the proxy output is byte-identical to main.


## 2026-12-29: learned fusion weights (HANDOFF item 1, opt-in)

**Done**
- `scripts/train_fusion.py` fits an L2-regularised logistic regression (numpy, Newton/IRLS,
  bias included) on the planner's six evidence features (`rank`, `lexical`, `app`, `task_app`,
  `literal`, `literal_rank`), for the whole task and every decomposed step, labelling each
  candidate 1 if it is a needed tool. Training sets: ToolRet dev (`restgpt-tmdb`,
  `restgpt-spotify`, `taskbench-daily`, `ultratool`, `apigen`, seed 7) plus demo `heldout` and
  `tuned`, keyword-only: 59,750 candidate rows, 2,549 positives. Writes
  `src/quiver/data/fusion.json` (λ=100 chosen on dev; weights: bias −5.836, rank 2.161,
  lexical 1.850, app 0.240, task_app 0.069, literal 0.196, literal_rank 0.294). Deterministic
  and re-runnable.
- `QUIVER_FUSION=learned` scores candidates with the fitted weights. The relative `floor`
  (0.35) is disabled for the learned path: sigmoid probabilities fall off much faster than
  RRF scores, and with the floor on, dev loadouts were cut short (mean length at k=10 5.3
  instead of 9.6 on restgpt-spotify). `rrf` stays the default and is unchanged.
- Fixes both known defects on dev: `"cancel tomorrow's standup."` now ranks
  `calendar__delete_event` first (4th under rrf; the time-entity bonus no longer beats the
  much stronger lexical match), and the learned `app` weight (0.240) is far below `rank`
  (2.161) and `lexical` (1.850) instead of a second full-weight ranking.
- `scripts/experiments/realfix_eval.py` reports complete/recall split by number of needed tools
  (ToolRet buckets 1, 2, 3, 4+; demo 1, 2, 3+).
- Tests: `tests/test_fusion.py` (9: fusion.json loading, sigmoid scoring, end-to-end learned
  plan, both defect checks, full-depth fill, env flag, default rrf, training feature/label
  extraction). 300 tests pass, ruff clean. Pre-registration and results:
  `evals/PREREG-fusion.md`; raw numbers in `evals/real-fixes/fusion-*.json`.

**Numbers vs main (keyword-only)**
- Dev complete@5/@10: restgpt-tmdb 46.3/57.4 → 46.3/57.4; restgpt-spotify 30.0/57.5 →
  30.0/57.5; taskbench-daily 82.5/95.0 → 82.5/95.0; ultratool 26.0/46.0 → 25.0/45.0; apigen
  75.0/81.5 → 75.5/81.5. Demo heldout @3/5/8 70/90/100 → 80/95/100; tuned 68/84/96 →
  64/92/100.
- Blind ToolRet complete@5/@10: ToolBench 0–199 35.0/48.0 → 35.0/48.0; ToolBench 200–399
  28.0/39.5 → 28.0/39.5; ToolLens 9.0/15.0 → 9.5/15.0; ReverseChain 5.5/6.0 → 5.5/6.0;
  T-Eval step 38.0/64.0 → 38.0/66.0; AutoTools music 0.0/12.5 → 0.0/12.5; API-Bank 38.6/43.6
  → 39.6/43.6; AppBench 50.0/65.6 → 50.0/65.6. Sum @5+@10 498.3 → 501.8 (+3.5).
- Blind demo complete@3/5/8: blind 68/84/92 → 72/84/92; blind2 60/80/87 → 67/83/97; blind3
  80/93/97 → 80/87/93 (−2 tasks at k=5); blind4 80/90/95 → 65/75/85 (−3 tasks at k=5, −2 at
  k=8).

**Decision:** rule (c) fails (demo blind3 and blind4), so learned fusion ships **opt-in behind
`QUIVER_FUSION=learned`**; `rrf` stays the default and README benchmark numbers are unchanged.

## 2026-12-29: request splitting by retrieval evidence (opt-in, `QUIVER_SPLIT`)

**Done**
- **Request splitting (variant B, opt-in).** In `Planner`/`decompose`, with `QUIVER_SPLIT=1`
  a fragment that names no catalog action word stays its own step when its top keyword
  (BM25) tool is not among the top 5 tools of the step it would merge into. Keyword-only
  evidence: one retrieval call for the fragment's top tool and one cached call for the
  target step's top 5; no new regex or word lists. Plain `decompose(task)` and
  `decompose(task, actions=...)` without a retriever keep the current behaviour. Off by
  default; main is unchanged without the flag. Pre-registered in
  `evals/PREREG-splitting.md`.
- **Evaluation runner** (`scripts/experiments/realfix_eval.py`) reports complete@5/@10 split
  by number of tools needed (1, 2, 3+); raw results in `evals/real-fixes/splitting-main.json`
  and `evals/real-fixes/splitting-v1.json`.
- **Tests** (`tests/test_splitting.py`): a fragment outside the merged step's top 5 stays
  its own step; a detail fragment inside the top 5 still merges; `QUIVER_SPLIT` toggles it.
  291 tests pass, `ruff check src tests scripts` clean.

**Numbers (keyword-only, complete@5 / complete@10, main → variant)**
- Dev: tmdb 46.3/57.4 → same; spotify 30.0/57.5 → same; taskbench-daily 82.5/95.0 →
  85.0/95.0 (+2.5/0); ultratool 26.0/46.0 → 25.5/43.0 (−0.5/−3.0); apigen 75.0/81.5 →
  74.0/81.0 (−1.0/−0.5); demo heldout 70/90/100 → same, tuned 68/84/96 → same. Dev sum
  @5+@10 597.2 → 594.7.
- Blind (run once): ToolBench 0–199 35.0/48.0 → 36.5/48.0; 200–399 28.0/39.5 → 29.0/38.5;
  ToolLens 9.0/15.0 → 10.0/14.0; ReverseChain 5.5/6.0 → same; T-Eval step 38.0/64.0 →
  38.0/62.0; AutoTools music 0.0/12.5 → same; API-Bank 38.6/43.6 → same; AppBench
  50.0/65.6 → same. Blind sum @5+@10 498.3 → 497.8 (−0.5; @5 +3.5, @10 −4.0). Demo blind
  1–4 unchanged (68/84/92, 60/80/87, 80/93/97, 80/90/95).

**Decision**
- Rule (a) fails (blind sum −0.5), (b) fails (T-Eval step −2.0 at @10; ToolBench 200–399 and
  ToolLens −1.0 at @10), (c) passes (no demo blind loss). Ships **opt-in** behind
  `QUIVER_SPLIT=1`; not on by default.
- Example "read my notes file and remember who the budget owner is": the fragment now stays
  its own step (top `deepwiki__read_wiki_contents` is outside the filesystem step's top 5),
  but the loadout still misses the memory write tool; offline real-server suite 8/12 on
  both settings.
- Dev loss causes left as follow-up: value/number fragments split on commas and lexical
  noise takes slots; >6 split steps can push action steps past `max_intents=6`.

## 2026-12-29: dense-default (HANDOFF item 4)

**Done**
- **One dense resolver** (`quiver.retrieval.dense.resolve_backend` / `resolve_embedder`):
  `settings.dense.backend` defaults to `none` (keyword-only); explicit `fastembed` (needs the
  `dense` extra), `auto` (hybrid if fastembed is installed, else keyword), or
  `QUIVER_DENSE_BACKEND` selects the backend (proxy `--dense` wins; env overrides config).
  A backend or model that cannot load warns once and falls back to keyword search instead of
  crashing. Gateway, proxy and `quiver eval` all use it. Making `auto` the default waits for a
  pre-registered hybrid evaluation on the desktop.
- **Proxy and eval defaults kept:** the proxy still chooses its embedding model by default
  (hybrid with the dense extra, one warning + keyword without; `--dense ''`/`none` forces
  keyword). `quiver eval` stays keyword-only unless `--dense`, `settings.dense.backend` or
  `QUIVER_DENSE_BACKEND` selects fastembed/auto; `--dense` uses the persistent `DenseIndex`
  vector cache under the data directory (`vectors.json`, model cache under `models/`) like the
  gateway instead of re-embedding every run.
- **Vector cache identity fix:** `DenseIndex` keys each cached vector (tool text and example
  text) by model + sha256 of the exact embedded text, not the tool fingerprint + expansion
  count, so sharing `vectors.json` between gateway and eval cannot reuse vectors for different
  example requests. Regression test covers two expansions on the same tool fingerprint.
- **Docs and tests:** README quick start, `quiver init` sample, CONFIGURATION and HOW-IT-WORKS
  explain hybrid requires the dense extra plus backend fastembed/auto (or env); tests/conftest
  sets QUIVER_DENSE_BACKEND=none; resolver tests use fakes/monkeypatch. Demo eval output
  (`quiver eval -k 8`, with and without `--no-examples`) identical to main in keyword mode.
  285 tests pass, ruff clean.

**Limits**
- Proxy still caches vectors in memory (`CachingEmbedder`) and uses fastembed's default model
  cache; only gateway and `quiver eval` share `<data_dir>/vectors.json` and `models/`.

## 2026-12-29: one-shot commands don't supervise

**Done**
- `UpstreamPool(..., supervise=False)`: connects to each upstream once, reads its tools and holds
  the connection until the pool closes, with no heartbeat task, no `subscriptions/listen`
  listener and no reconnect loop. `supervise=True` (the default) is unchanged for `quiver serve`.
- `quiver search` (through `SnapshotPool`), `quiver status`, `quiver approve` and
  `quiver expand` construct their pools with `supervise=False`; tool lists, status/health
  output, snapshot writes and clean shutdown on exit are unchanged. Error messages from an
  unsupervised pool no longer promise a reconnect.
- Tests: 271 pass (7 new), `ruff check src tests scripts` clean.

## 2026-12-29: snapshot-statefile (HANDOFF item 6)

**Done**
- **Catalog snapshot writes through `quiver.statefile`.** `Snapshot.save` no longer writes
  its own shared `.tmp` file and replaces it: it merges this process's new entries into
  `<data_dir>/catalog-snapshot.json` with `update_json` (inter-process lock, unique temp
  file, fsync, private permissions), reading the file as it is on disk now. Entries other
  processes saved for configured servers are kept; for a server both recorded, the newer
  observation (by `fetched`) wins; servers no longer configured are still dropped. The data
  directory is created 0700 and the snapshot and lock files are 0600, so concurrent
  searches or gateways no longer clobber each other's entries or crash on the shared temp
  name.
- Tests: concurrent process writers keep every server, two writers merge, newer
  observation wins, private dir/file/lock permissions, wrong-format file replaced; 264
  tests pass, ruff clean.

**Limits**
- The snapshot's `screen` key stays one per file: the last save sets it, so a change to
  `approvals.json` or the screen settings still makes all entries stale until re-fetched
  (as before).

## 2026-12-29: named-server cap (branch `named-server-cap`, opt-in behind `named_server_cap`)

**Done**
- **Named-server cap, opt-in.** `settings.named_server_cap: true` (default `false`) makes
  `Gateway.cap_per_server` stop lifting the per-server cap when the task names a server: a
  named server gets `max(max_per_server, number of steps whose top tool is on it)` slots.
  Steps come from `Planner.step_tops` (shared `_step_search` with `_plan_main`; same
  `decompose`/`actions`, no new regex or word list), the named server's step-top tools lead
  the refill, and configured-name matching is case-insensitive ("GitHub" names `github`).
  Only the configured name in the user's words relaxes the cap; learned app vocabulary is not
  trusted. Flag off = main's behavior unchanged (old lifting rule and old matching).
- **Tests** (`tests/test_server_cap.py`): flag off keeps main's behavior (`github` lifts the
  cap: 6 of 8 on the check task, all 8 on the five-step task with `max_per_server: 2`;
  camel-case "GitHub" still misses and is capped at 5); flag on caps the check task at
  max(5, 1) = 5 in both spellings and keeps a five-step named server's five step tops with
  other servers capped at 2. Config parsing and `docs/CONFIGURATION.md` updated.

**Evaluation** (post-hoc prereg: `evals/PREREG-named-server-cap.md`, written after the change
because pre-registration before code was missed; runner `scripts/experiments/named_cap_eval.py`,
raw `evals/named-server-cap/`). Measured through `Gateway.find`, keyword-only, demo example
requests loaded, main `c6ca4ef`:
- **Default parity (flag off)**: loadouts identical to main on **162/162 tasks at every k**
  (150 demo @3/5/8 + 12 real @5/8), complete numbers identical.
- **Flag on vs main**, complete@3/@5/@8: heldout 65.0/85.0/100.0 → 65.0/75.0/100.0
  (**−10.0 pts @5**); tuned 64.0/76.0/96.0 → 56.0/76.0/96.0 (**−8.0 pts @3**); blind
  56.0/76.0/92.0 → 52.0/68.0/92.0 (**−4.0 @3, −8.0 @5**); blind2 50.0/76.7/86.7 →
  53.3/73.3/86.7 (+3.3 @3, −3.4 @5); blind3 70.0/83.3/96.7 → 63.3/83.3/96.7 (**−6.7 @3**);
  blind4 75.0/85.0/95.0 → 80.0/85.0/95.0 (+5.0 @3). **@8 unchanged on all six sets**; all 150
  demo tasks @5 120→115 (80.0%→76.7%, 0 wins / 5 losses), @3 94→91, @8 141→141.
- Real-server regression (12 tasks): complete 5/12→5/12 @5 and 8/12→8/12 @8; groups
  13/24→13/24 and 16/24→16/24; one task's loadout changed, no completeness change.
- Coverage (flag on): 41/150 demo tasks name a configured server; the cap trims picks on
  19/17/13 (k=3/5/8) and changes loadouts on 17/15/9. Real: 4/12 name a server, trims 1,
  changes 1.
- **Rule outcome**: demo blind `blind` drops 2 tasks at k=5 (more than the one task allowed
  by the blind-set rule) → fails the keep-on-by-default rule; k=8 has no drops and the
  real-server check is unchanged. **Decision: default off behind
  `settings.named_server_cap`**; flag-on numbers are in the prereg.

**Limits**
- The flag-on losses are named single-app tasks needing more than the base cap (3 at k=5):
  the cap trims the server's tools and fills the freed slots from unrelated servers. At k=8
  (cap 5) no demo task loses completeness.
- The check task still lacks `shell__grep_code` (retrieval wording, not this change).
- Default `cap_per_server` still lifts the cap for a server named in the task and still
  misses camel-case "GitHub" (main behavior); both change only with `named_server_cap: true`.

## 2026-12-29 (evening): handoff

Development is being handed to another coding agent. Current state, measured results and the
ordered to-do list are in `docs/HANDOFF.md`; agent rules are in `AGENTS.md`. Merged today
after the entries below: e2e-fixes (locked state files, clean CLI errors, explicit expand
egress), real-server-fixes (no empty loadouts, CLI snapshot, download progress), usage lane,
gateway and proxy audit fixes. 259 tests pass.

## 2026-12-29: neutral branch (no default provider, capability detection, honest ToolBench)

**Done**
- **No default provider.** `quiver proxy` forwards only where you tell it: `--upstream`
  (Anthropic format) and/or `--openai-upstream` (OpenAI format), from the flag, else
  `QUIVER_UPSTREAM` / `QUIVER_OPENAI_UPSTREAM`, else the new `proxy:` section of `quiver.yaml`.
  With neither it exits with a one-line example; a route with no upstream answers 404 in its
  own error format.
- **Capability detection replaces the host-name list** for `auto`. The first request to an
  unknown Anthropic-format upstream and model runs natively and is checked: a 4xx that a
  pinned retry of the same request does not reproduce means "rejects"; a call to a deferred
  tool that no search loaded means "ignores"; a request with `tool_reference` blocks coming
  back clean confirms native. Failures are answered in pinned mode before the client sees
  anything (streams are buffered during the check). Results are kept per upstream and model,
  in memory and in `~/.cache/quiver/upstreams.json` (`--capability-cache`), re-checked after
  a week. `--mode` still forces a mode.
- **README** reads as provider-neutral: generic placeholders in the quick start and a table
  of upstream URLs checked against each provider's docs. Benchmark runs name the model as
  the one tested with.
- **ToolBench re-measured** with the fixed harness (parameters kept) on requests 1-200 and
  201-400 (`toolret_eval.py --offset`, new). Keyword-only Quiver vs BM25, complete@5: 35.0 vs
  34.0 and 28.0 vs 27.0; complete@10: 48.0 vs 45.0 and 39.5 vs 37.0. The old "+3.5 points at
  5" claim is withdrawn; README now says outside single-search retrieval matches plain
  keyword search.

**Limits**
- A native try that a fallback upstream served is credited to the primary upstream; a
  rejection is only recorded when the primary itself refused.
- An upstream that accepts `defer_loading` and `tool_reference` but quietly sends every tool to
  the model anyway, and whose model never calls an unloaded tool, is recorded as native: the
  answers are right, only the token savings are missing. Usage-based detection was left out
  because token counts are not comparable across tokenizers.

## 2026-12-29: stream branch (live streaming in the proxy, CI)

**Done**
- **Live streaming** (`quiver/streaming.py` relays, `quiver/proxy.py` `stream_messages` /
  `stream_chat_completions`). A `stream: true` request is relayed while the upstream writes:
  text, thinking and other blocks go out at once; a tool call is held until complete, then a
  hidden call (`quiver_search_tools`, a `quiver_call` that is invalid) is answered in the proxy
  and a new round starts, and a real call is forwarded whole (pinned: as the real tool). Rounds
  after the first continue the same client message (same id; Anthropic block indices and OpenAI
  tool-call indices carry on; choice 0). The pinned ledger keys the message the client actually
  assembled (all rounds' text), so the next turn still replays byte for byte. Nothing goes out
  before the first visible content, so a failure before then is still a plain HTTP error;
  after it, an Anthropic `error` event / OpenAI error chunk + `[DONE]`. The loop detector runs on
  the live stream: cut-off blocks are closed and the message ends with `max_tokens` / `length`
  and the `quiver` note. Retries/fallbacks happen only while the client has nothing of the
  current round (`Upstream.complete(sink=...)`, per-attempt `delivered`). A client disconnect
  cancels the upstream request. Non-streaming requests are unchanged; the old
  complete-then-replay SSE helpers now share the same event synthesizer.
- **CI**: `.github/workflows/ci.yml`, Python 3.12 and 3.13, `ruff check src tests scripts`,
  `pytest -q` (the old single-version job also ran `quiver eval`; dropped, it is a benchmark).
  Tests verified to pass with IPv4/IPv6 connects blocked and in a fresh venv from `.[dev]`.

**Limits**
- The client's final `usage` is the last round's (as unstreamed); hidden rounds are in `/quiver/stats`.
- Tool-call arguments reach the client in one piece, not incrementally; the client waits
  silently during a tool search (no keep-alive pings).
- OpenAI streams: only choice 0 is relayed (`n` > 1 is not supported).
- Out of search rounds with only hidden calls, the answer ends with the "could not find the
  right tools" text in every mode, streamed or not (unstreamed native/inline used to return the
  last search call as is; fixed on fix-proxy, #22).

## 2026-12-29: cache branch (prompt-cache work + proxy resilience)

**Done**
- **Proxy pinned mode** (`quiver/pinned.py`, `quiver/proxy.py`). The tools array sent upstream never
  changes: `quiver_search_tools`, a `quiver_call(name, arguments)` dispatcher, and the core tools.
  Found tools come back as slim schemas in the search result (message stream, append-only). A
  `quiver_call` is checked against the real tool's JSON Schema (jsonschema); a bad call gets the
  errors plus the schema and is retried inside the proxy. The client only ever sees normal calls
  of the real tools. A content-addressed ledger (hash of everything before an assistant message +
  that message) remembers what the upstream saw, hidden search turns included, so the next client
  turn is replayed byte-for-byte; on a miss (restart, edited history) real calls are rewritten
  into `quiver_call` form deterministically. Both `/v1/messages` (Anthropic) and
  `/v1/chat/completions` (OpenAI) are served. Usage of the hidden rounds is counted in
  `/quiver/stats`; the client's response carries the last round's usage (it is read as context
  size by clients such as Claude Code).
- **Mode choice**: `auto` = native for Anthropic-format upstreams with `defer_loading` (DeepSeek,
  anthropic.com), pinned everywhere else, always pinned for `/chat/completions`. `inline` is
  explicit only now (it was auto's choice for resellers before).
- **Canonical serialisation**: tools are sent with sorted keys, core tools sorted by name, the
  search tool's name list sorted; equal catalogs give equal bytes in any order.
- **Cache breakpoints (native mode)**: `cache_control: ephemeral` on the last tool that is in the
  prompt (deferred tools can't carry one) and on the last block of the client's latest message;
  never more than 4 counting the client's, never on a block the client marked. `cache_breakpoints=False`
  / `--no-cache-breakpoints` turns it off. Client-marked tools are not deferred.
- **Read-only memo in the gateway**: identical calls (same canonical arguments) of read-only tools
  within `memo_ttl_s` (default 60 s, 0 off) in one session return the remembered result with a
  note. Read-only = `readOnlyHint` when the server says (a `destructiveHint` rules it out), else
  the existing read-verb check from `signals.py` (now `names_a_read`). Any other call clears the
  session's memo; errors are never stored; the loop guard still sees repeats.
- **Agent benchmark**: the `pinned` condition now runs the real proxy end to end (client sends all
  tools, as in `all`); rows carry `uncached_tokens`; the report prints it. Offline test with a stub
  model behind a simulated prefix cache.
- **Proxy resilience** (`quiver/resilience.py`, `quiver/streaming.py`, `quiver/repetition.py`):
  upstream is always streamed and read back into one message; separate connect / first-byte /
  idle / total timeouts; retries with exponential backoff and equal jitter, honouring
  `Retry-After`/`retry-after-ms`; a 429 is a concurrency limit (short wait) when the provider's
  rate-limit headers show quota left or its error names concurrency, else a rate limit (long
  wait, or the reset header); 5xx/408/timeouts/dropped streams retried, other 4xx not; nothing
  retried once output was handed on; per-upstream concurrency limiter (queues in the proxy);
  circuit breaker (5 failed attempts, 30 s, half-open trial) with fallback upstreams
  (`--fallback`, `--openai-fallback`, optional model override); default output cap 8192 when the
  client sets none; degenerate output stopped mid-stream, trimmed to one copy of the loop, marked
  `max_tokens`/`length` with a `quiver.stopped: repetition` field. Stats: retries, aborts,
  breaker_trips, fallbacks, timeouts, upstream_errors, queued.

**Measured**
- Loop detector (32-char n-grams, 6,000-char window): repetition ratio on this repo's prose, code,
  Markdown and lexicon JSON peaks at 0.21; on 60-issue JSON lists 0.47 (compact) / 0.53 (pretty).
  Sentence, word and paragraph loops reach 0.92 to 1.00 and trip after 1,517 chars; 400- and
  800-char-period loops trip at 0.85 after 2.7k / 5.4k chars; a 1,200-char period does not (0.80).
  Threshold 0.85.
- Offline stub benchmark (not a model measurement): share of input served from cache, pinned 69%
  vs quiver (append-to-list) 62% vs all 66%; uncached tokens pinned 1,700 vs all 5,670. Real-model
  runs still to do.

**Limits**
- ~~The proxy buffers each answer before the client sees it.~~ Fixed on the `stream` branch
  (live streaming, see above).
- Fallbacks must speak the same wire format as the request; no cross-format translation.
- Pinned mode drops a search or an invalid call that shares a turn with valid real calls.
- The ledger is in memory (LRU, 20k turns): a proxy restart costs one cache miss per conversation.

## 2026-12-29: v0.3.1

**Done**
- Two more blind sets, with the third written before any v0.3 change.
- Retrieval fixes from misses on blind set 2 and ToolRet: app words inside file names or
  URLs no longer count ("docker-compose.yml"); a step only inherits the app named in another
  step when no step names one; a literal only one app takes ("#design", "PAY-12") implies
  that app; phrase lexicon ("log into", "catch me up", "from X to Y"); prerequisite
  closure runs the moment a tool joins, skips readers that need the same ID, falls back to
  description overlap, knows ID aliases (thread_ts → messages), and prefers search tools
  when the request names something ("shows like Breaking Bad"); steps must fit the whole
  request (gate); detail fragments merge into their step; URLs and versions no longer split
  steps; the exact-name bonus only applies to specific names.
- Loop guard: tells the model when it repeats an identical call or hammers one tool.
- Outside benchmark (ToolRet), latency benchmark, batched query embeddings with numpy search.
- Proxy inline mode for Anthropic-format endpoints that ignore `defer_loading` (Agnes,
  resellers); tested end to end against Agnes.

**Measured**
- Blind set 3: 90% at 5 tools, 93% at 8 (plain search: 53% and 57%).
- ToolBench (13,862 tools, held out): 36.5% vs 33.0% at 5.

## 2026-12-29: v0.2

**Done**
- Core gateway on the official MCP Python SDK 2.4.1: stdio, Streamable HTTP and in-process
  upstreams; five meta-tools; append-only loadout with `list_changed`; `quiver_call`
  fallback; provider-safe names (≤64 chars, `^[a-zA-Z0-9_-]+$`).
- Retrieval: BM25 with field weights and an everyday-words lexicon, a fastembed dense path
  (snowflake-arctic-embed-m), RRF fusion (k=20), and an optional cross-encoder reranker.
- Whole-task planner: step decomposition, coverage-first fill, then depth.
- Signals: app affinity, argument affordance, prerequisite closure.
- LLM-written example requests per tool (`quiver expand`), cached by tool fingerprint.
- Usage memory (SQLite, local): learned queries, companions, next steps, repeated
  sequences, per-project profiles with warm-start loadouts.
- Self-healing calls; `quiver_pipeline` (safe code mode); result trimming with handles;
  description safety screen.
- `quiver proxy`: Anthropic-format model proxy that drives DeepSeek's native deferred
  tool loading.
- Benchmarks: blind/dev/tuned retrieval sets, and an end-to-end agent benchmark on a free
  keyless model.
- 26 tests (unit, MCP end-to-end, proxy); ruff clean; CI workflow.

**Measured** (blind set, committed before tuning)
- Every needed tool in a 5-tool loadout: 88% (plain keyword search: 48%).
- 8 tools: 92% (52%). 3 tools: 60% (36%).
- Agent benchmark, Nemotron 3.5 Super (free), 23 blind tasks: Quiver 91% at 11.3k input tokens, all tools 91% at 53.5k, search gateway 96% at 8.0k. Search matched or beat Quiver on accuracy here; details in docs/BENCHMARKS.md.

**Decisions**
- Reranker off by default: no gain once example requests are on (dev set 90% at 5 tools
  either way) and about 6x slower on CPU.
- Upstreams connect in parallel, each in its own owner task, since MCP client cancel scopes
  must be entered and exited in the same task. A broken server is reported and skipped.

**Next**
- Real-server validation (GitHub, filesystem, Slack official servers) and ToolRet run.
- Auto-promote repeated sequences into named pipeline shortcuts.
- Streaming passthrough in the proxy (it currently streams the final message only).
- OpenAI Responses-format proxy.

**Known limits**
- Benchmarks are small and synthetic. Treat them as a regression suite.
- The lexicon is English-only.
- `quiver expand` defaults to a free shared endpoint that may log prompts. It only sends
  tool names and descriptions, never your data. Point it at your own model with
  `QUIVER_LLM_BASE_URL`, `QUIVER_LLM_MODEL` and `QUIVER_LLM_API_KEY`.

## 2026-12-28: v0.1
- First working gateway, retrieval, planner, reducer, usage memory, demo fleet and evals.
