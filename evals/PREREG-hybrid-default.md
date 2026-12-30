# Pre-registration: hybrid (`auto`) as the default dense backend (written 2026-12-29, before the evaluation)

## Question

Should the gateway and evaluation default change from keyword search (`settings.dense.backend: none`) to `auto` — i.e. hybrid search (BM25 + dense vectors fused with RRF) when the optional `dense` extra is installed, using the default model `snowflake/snowflake-arctic-embed-m` through `fastembed` on CPU — and stay keyword-only when the extra is not installed?

This is HANDOFF §4 item 4 and the follow-up to PR #2 (`dense-default`). PR #2 added the single resolver in `quiver.retrieval.dense` (`resolve_backend` / `resolve_embedder`: explicit CLI flag > `$QUIVER_DENSE_BACKEND` > `settings.dense.backend`; `auto` = `fastembed` if installed, else `none`; a model or backend that cannot load warns once and falls back to keyword) and fixed vector-cache identity, but kept `settings.dense.backend` defaulting to `none` until a pre-registered evaluation could run on Mikey's desktop. The proxy already chooses hybrid with the dense extra installed. This evaluation measures whether making `auto` the default for the gateway and `quiver eval` is safe, keeping the resolver and cache fix from PR #2 intact.

What changes if the rule passes: `Settings.dense_backend` and `load_config`'s default become `auto` (explicit config, `$QUIVER_DENSE_BACKEND` and the proxy `--dense` flag still force the backend), the proxy uses the same default, and README / `quiver init` / `docs/CONFIGURATION.md` / `docs/HOW-IT-WORKS.md` and tests are updated. If the rule fails: the default stays keyword (`none`), the negative result is recorded in `STATUS.md`, and only the pre-registration and numbers land.

No retrieval, planner, fusion, grounding or lexicon code changes are made for this evaluation. As built today, `HybridRetriever()` with no dense index uses the hand lexicon while `HybridRetriever(dense)` turns the lexicon off (`default_lexicon = "none"`); switching the default therefore switches the whole retriever path exactly as production would, and this evaluation measures that path as-is.

## Sets

All sets are run on the same machine (`cachyos-x8664`, 6 cores, 15 GB RAM, GTX 1660 SUPER), same code (`origin/main` at 003e5c7 plus the reporting-only runner addition described below), sequentially, keyword first then hybrid, with `seed = 7` and the default planner settings (signals on; no usage store, so the usage lane is inactive). Demo sets use the packaged example requests (`src/quiver/data/demo_expansions.json`), as `quiver eval` does by default.

**Dev** (reported; may reveal problems, never used to pick knobs — there are none):

- ToolRet `restgpt-tmdb` (limit 300 → 54 requests), `restgpt-spotify` (300 → 40), `taskbench-daily` (300 → 40), `ultratool` (200 → 200), `apigen` (200 → 200).
- Demo `heldout` (20 tasks) and `tuned` (25 tasks), complete@3/@5/@8.

**Blind** (the rule is applied here, run once after freezing; no settings are chosen from them):

- ToolBench seed-7 requests 0–199 and 200–399 (`toolbench@0`, `toolbench@200`), each over the corpus of its needed tools' APIs (13,862 tools for 0–199; dense embedding must not be skipped by a size cap).
- ToolRet `toollens`, `reversechain`, `t-eval-step`, `autotools-music`, `apibank`, `appbench` at limit 200 (actual n is whatever the task file holds, as in `evals/real-fixes/main.json`: toollens 200, reversechain 200, t-eval-step 50, autotools-music 32, apibank 101, appbench 32).
- Demo `blind` (25), `blind2` (30), `blind3` (30), `blind4` (20) at k = 3/5/8.

The set definitions, limits and offsets are exactly `scripts/experiments/realfix_eval.py`'s `DEV` and `BLIND` lists and demo sets (the same sets as `evals/PREREG-real-server-fixes.md`). Keyword numbers are measured fresh with the same runner on the same machine; they are expected to reproduce `evals/real-fixes/main.json` (no retrieval change landed since).

## Metric

- ToolRet: **complete@5** and **complete@10** (every needed tool in the top k) primary; recall@5/@10 secondary; split by number of needed tools into buckets `1`, `2`, `3`, `4+` (complete and recall per bucket).
- Demo: **complete@3**, **complete@5**, **complete@8** (primary decision at k=5 and k=8), split by number of needed tools into `1`, `2`, `3+`.
- Every number is reported against keyword, wins and losses, including per-set deltas and the requests that changed completeness.

## Knobs

None. The model is the default `snowflake/snowflake-arctic-embed-m` (fastembed, CPU), dense depth and RRF settings are `HybridRetriever` defaults, planner settings are defaults, example requests are on for demo sets. Keyword = `realfix_eval.py` without `--dense` (`HybridRetriever()`), hybrid = `realfix_eval.py --dense snowflake/snowflake-arctic-embed-m`. No setting is chosen on dev or blind data.

## Keep/drop rule

Make `auto` the default only if all three hold:

- **(a)** summed ToolRet blind complete@5 + complete@10 over the eight ToolRet blind sets is **not lower** for hybrid than for keyword;
- **(b)** **no single ToolRet blind set drops more than 1.0 point** at @5 or at @10 (hybrid − keyword);
- **(c)** **no demo blind set drops more than one task** at k=5 or k=8 (hybrid complete count vs keyword; a drop of 2 or more tasks on any of `blind`, `blind2`, `blind3`, `blind4` at either k fails).

Otherwise keep keyword as the default and report every number. The same rule is applied mechanically after the runs, and the decision is recorded here with the results.

## Procedure (fixed before running)

1. Create the venv (`.venv`, Python 3.12), install `-e '.[dev,dense]'` plus `pyarrow` and `huggingface_hub`, and fetch the ToolRet evaluation data into `.cache/toolret` with `scripts/train_retriever.fetch_eval` (gitignored, never committed).
2. Add reporting-only output to `scripts/experiments/realfix_eval.py` (complete/recall split by needed-tool bucket, and exact complete counts; scoring and loadouts unchanged), then run keyword and hybrid sequentially over `--sets dev,blind,demodev,demo`. Dense vectors are cached under the worktree `.cache/`; no `--max-dense-tools` cap is applied, so ToolBench embeds all 13,862 tools.
3. Cross-check the demo sets covered by `quiver eval` (`blind`, `heldout`, `tuned`) at k=5 and k=8 with `quiver eval -k K` and `quiver eval -k K --dense` under a dedicated `QUIVER_HOME` inside `.cache/` (persistent vector cache), to confirm the resolver path gives the same complete@k as the runner.
4. Save raw results under `evals/hybrid-default/` (`keyword.json`, `hybrid.json`, plus the `quiver eval` logs), append the tables and rule outcome to this file, and apply the rule.
5. If the rule passes, implement the default change on this branch and open a PR; if it fails, commit this file, the results and a `STATUS.md` entry, and open a docs-only PR. Never merge, never push to `main`.
