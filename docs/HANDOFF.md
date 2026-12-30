# Quiver developer handoff (2026-12-29)

This is where development stands and how to continue it. Read `AGENTS.md` (the rules) first,
then this file, then `docs/HOW-IT-WORKS.md`.

## 1. What Quiver is

An MCP gateway and model proxy. Agents connected to many tools waste tokens on tool
definitions and pick wrong tools. Quiver predicts the set of tools a whole task needs, loads
only those, and keeps the prompt cache stable while doing it.

Two ways in:
- **Gateway** (`quiver serve`): sits between an MCP client and many MCP servers; exposes a
  small loadout plus five meta-tools (`quiver_find_tools`, `quiver_call`, `quiver_result`,
  `quiver_pipeline`, `quiver_catalog`).
- **Proxy** (`quiver proxy`): sits between an app and any model API (OpenAI-compatible or
  Anthropic format). Modes: `native` (provider's deferred loading), `pinned` (frozen tool
  list + dispatcher, cache-safe anywhere), `inline`; `auto` detects what the upstream supports.

## 2. State at handoff

- `main` at the merge of `e2e-fixes` (2026-12-29), version string 0.4.0 (bump to 0.5.0 on
  the next release; STATUS.md is a living log, newest first).
- **259 tests pass**, `ruff check src tests scripts` clean, GitHub Actions CI green on
  Python 3.12 and 3.13.
- All feature branches below are merged. Unmerged and kept for reference: `invent`
  (explain-away prototype, null result) and `wip-multivector` (unmeasured multi-vector dense
  experiment). Neither should be merged as is.

### Merged today (most recent first)
| Branch | What |
|---|---|
| e2e-fixes | `statefile.py`: every state file written under an inter-process lock with read-merge-write and unique temp files (fixed a real crash: two processes saving approvals). Private permissions (dirs 0700, files 0600). `QuiverError` → one-line CLI errors, exit 2, `--debug` for tracebacks. `quiver expand` sends nothing unless an endpoint is configured or `--use-default-endpoint` is passed. |
| real-server-fixes | Evidence fallback (`prior.py`): no empty loadouts. CLI catalog snapshot (`snapshot.py`): `quiver search` 0.69 s vs 3.6 s on 8 servers. Download progress for first-run models. Opt-in: learned literal grounding (`grounding.py`, `QUIVER_GROUNDING=learned`), substitutes model (`QUIVER_SUBSTITUTES=1`, rejected on dev), learned-fusion hook (`QUIVER_FUSION=learned`, weights NOT trained, raises if set). Offline real-server check. |
| usage-lane | `usage_lane.py`: past requests as a separate, log-calibrated channel; on by default after 20 logged requests (`QUIVER_USAGE_LANE=0` off). |
| fix-gateway | 16 audit fixes: structural poisoning screen, approvals + `quiver approve` (rug-pull holds), injective tool names, upstream heartbeat/reconnect/list_changed, env passthrough for proxy/CA vars, real startup errors, per-server cap (`max_per_server`). |
| fix-proxy | 12 audit fixes: circuit breaker permits, per-attempt stream state, incremental UTF-8 SSE, browser/DNS-rebinding guard, search off the event loop, output-cap field per API, idle timeouts. |
| readme-v2 | Short README, branded benchmark cards (`docs/assets/make_benchmark_cards.py` redraws them). |
| neutral | No default provider; capability detection; honest ToolBench numbers. |
| trained-retriever | `scripts/train_retriever.py` + `docs/TRAINING.md` (GPU run not done yet). |
| stream | Live streaming in the proxy; CI. |

## 3. Measured results (the honest picture)

| Benchmark | Result |
|---|---|
| Agent run, own 28-task blind3 set, DeepSeek V4 Flash, v0.3.1 | Quiver 86% solved at 12,173 input tokens/task; all tools 82% at 40,354; plain search gateway 86% at 20,719. ~3.3x fewer tokens than all tools; accuracy is a tie (one task = 3.6 points). |
| ToolRet ToolBench, keyword, complete@5/@10 | Requests 1–200: Quiver 35.0/48.0 vs BM25 34.0/45.0. Requests 201–400: 28.0/39.5 vs 27.0/37.0. A tie at 5, small lead at 10. |
| Usage lane, ToolBench, logs = requests 400–1099, test = 0–399 | Seen-in-logs: 26.8/38.4 → 55.1/73.2. Never-logged tools: 34.0/46.6 → 33.2/45.8. |
| Search model comparison (dense only, CPU) | ToolRet avg complete@5/@10: Qwen3-Embedding-0.6B 42.3/60.1; bge-small 34.8/49.6; arctic-m (current default) 32.6/46.6; nomic 30.6/43.5. Tool-tuned 0.6B models not measured (need GPU). |
| Real servers (8 servers, 56 tools, `evals/real-servers/`) | Keyword 8/12, hybrid 9/12. Regression check only; never tune on it. |
| Outside E2E (Mikey's DeepSeek agent) | 137/138 harness checks passed before the e2e fixes. |

Where Quiver is weak: requests needing 3 or more tools (no tested search model tops 38%
complete@10 on those), near-duplicate tools crowding out a needed step, and single-search
accuracy is only level with BM25 on outside sets.

## 4. What to do next, in order

1. **Learned fusion weights (fixes crowding and the bonus-rule problems).** The planner's
   search is already split into evidence features and a fusion step. Write
   `scripts/train_fusion.py`: run `_candidates` and `features` on ToolRet dev sets plus the
   demo heldout and tuned sets, label each candidate needed or not, fit logistic regression in
   numpy, write `src/quiver/data/fusion.json`. Pre-register, then run blind once. Known
   defects it should remove: the time-entity bonus beats a much stronger lexical match
   ("cancel tomorrow's standup"), and app affinity has the same weight as the base ranking.
2. **Named-server cap.** In `Gateway.cap_per_server`, when the task names a server, allow
   max(cap, number of steps whose top tool is on that server) instead of lifting the cap.
   Check on "search the codebase for TODO comments and open a GitHub issue listing them".
3. **Request splitting.** Keep a fragment as its own step when its top tool is not in the
   top 5 of the step it would merge into ("…and remember who the budget owner is").
4. **Dense default consistency.** One resolver in `retrieval/dense.py`: backend `auto` =
   hybrid if fastembed is installed, else keyword; config or `QUIVER_DENSE_BACKEND` forces
   it; warn once and fall back if the model can't load. Use it in gateway, proxy and
   `cmd_eval`; add a `tests/conftest.py` fixture setting `QUIVER_DENSE_BACKEND=none`; make
   `quiver eval --dense` use the persistent vector cache; update README quick start and
   `quiver init`.
5. **One-shot commands don't supervise.** Add `supervise=False` to the upstream pool for
   search, status, approve and expand: connect once, no heartbeat or reconnect loop.
6. **Snapshot writes through `statefile.py`.** `src/quiver/snapshot.py` still writes with
   its own `os.replace`; move it onto the shared locked helper.
7. **GPU work on Mikey's PC** (GTX 1660 Super): `python scripts/train_retriever.py all`
   (see `docs/TRAINING.md`), then `bash bench/embedders/run_gpu.sh`. Switch the default
   search model only if it wins on ToolRet dev and confirms on ToolBench held-out and the
   demo blind sets. Check the training data licence before publishing weights.
8. **Roadmap items with the best payoff** (details in the research packet): query-aware
   trimming of tool results in the proxy (the proxy trims nothing today), clearer error
   delivery with a fault type, calibrated loadout size at a target miss rate, popularity-
   corrected co-usage (`usage.companions()` has no lift correction), a realistic-payload
   test set, then a LiveMCPBench run.
9. **Grounding as default.** Needs realistic example values in the demo fleet's schemas,
   then a new pre-registered blind run. Only then remove the regexes in `signals.py`.
10. **Distill a tool-tuned embedder** (after the contamination check in QUIV-18). If
    opentoolsearch-0.6b is clean against our held-out sets, distil it into a small student
    (arctic-embed-s or bge-small size) with it as teacher on public training queries only,
    targeting most of its quality within the light default budget (<=150 MB model, <=500 MB
    RAM, p50 <=50 ms on a 4-core CPU). Pre-register `evals/PREREG-*.md` before training; GPU
    work one job at a time. Any switch of the default search model is still decided under
    the size-aware rule in §5.

## 5. How to measure (do not skip)

- Tune only on dev: ToolRet dev sets (restgpt-tmdb, restgpt-spotify, taskbench-daily,
  ultratool, apigen) and the demo heldout/tuned sets.
- Confirm on held-out: ToolBench (`scripts/toolret_eval.py --tasks toolbench --limit 200`,
  and `--offset 200` for a fresh slice), ToolRet sets never used for tuning, and the demo
  blind sets (`quiver eval`).
- Write `evals/PREREG-<change>.md` and commit it before writing code: the idea, the knobs,
  the blind sets, the metric (complete@5 and @10, split by number of tools needed) and the
  keep/drop rule. Run blind sets once, after freezing settings. Report every number, wins and
  losses.
- **Decision rule for shipping a default (owner's rule, 2026-12-30).** Outside benchmarks
  decide; the demo blind sets are a regression guard only, because they are small, have been
  read many times and were written alongside the hand rules being replaced.
  - *Outside (decides), size-aware rule (design: `docs/DECISION-RULE.md`).* This rule
    applies to future decisions only; the fusion / split / named_cap data already seen must
    not be re-decided under it. Per outside set and k in {5, 10}, take the paired
    per-request complete@k difference in percentage points and its paired bootstrap interval
    (resample requests within the set, same indices for both arms, B = 10,000, 95%
    percentile, fixed seed). The summed complete@5 + complete@10 across the held-out sets
    must improve: its bootstrap interval's lower bound strictly above 0. No set/k may drop:
    a set blocks when the upper bound of its paired interval lies below -1.0 percentage
    points, using the `1 - 0.05/M` percentile (Bonferroni over M = 2 × sets tests).
  - *Demo guard (blocks only).* Pool all demo blind sets (blind to blind4, about 105 tasks;
    a new blind set written for the run joins the pool and is stated in the
    pre-registration). Block a default only if the pooled set drops by more than 3% of tasks
    at k=5 or k=8, or any single task class collapses (for example the 1-tool bucket).
  - Write the tolerances down in the pre-registration before any run and never adjust them
    after seeing results. Fresh confirmation data is prepared and committed before the run.
    `evals/PREREG-decision-rule.md` records the earlier per-set rule and was not re-decided
    under the size-aware rule.
- Commands:
  - `PYTHONPATH=src python -m pytest -q` and `ruff check src tests scripts`
  - `quiver eval -k 8` (demo sets), add `--dense` for hybrid
  - `python scripts/toolret_eval.py --data .cache/toolret --tasks toolbench --limit 200 --dense none`
  - `python evals/real-servers/offline.py` (no servers needed)
  - `python scripts/agent_eval.py ...` for whole-task agent runs (needs an LLM endpoint;
    keep keys in environment variables, never in the repo)

## 6. Gotchas

- `mcp-server-sqlite` crashes with `mcp>=2`; pin `mcp<2` in its own environment.
- ToolRet data downloads to `.cache/`; `bench/embedders/run_gpu.sh` fetches it on first run.
- The demo blind sets have been looked at many times; treat new wins there with suspicion
  and lean on outside sets.
- Keep README short and plain; deep material goes in `docs/`. Redraw benchmark cards with
  `python docs/assets/make_benchmark_cards.py` after changing the numbers in it.
