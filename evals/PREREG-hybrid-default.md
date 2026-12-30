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

## Amendment 1 (2026-12-30): re-run on the new main and the new decision rule

The first complete keyword/hybrid pair was measured on main `003e5c7` / `f214389` (PR #2–#8; the defaults that PR #5, #6, #8 and #10 added are all opt-in, so keyword numbers were byte-identical on `003e5c7` and `f214389`). Hark then asked (2026-12-30 02:14 UTC) for the comparison to be run again on the new main and judged under the new default decision rule (AGENTS.md / docs/HANDOFF.md §5, merged in PR #10): outside benchmarks decide (summed complete@5 + complete@10 across the held-out ToolRet sets must improve, and no single outside set may drop more than 1.0 point at either k); the pooled demo blind sets become a regression guard only (block on a > 3% drop at k=5 or k=8, or a task-class collapse).

The branch was rebased on `77e7982` (PR #9, demo fleet schema example values; grounding default unchanged) and both arms were re-run on it with the same pre-registered sets and no knob change. The demo numbers on `77e7982` are identical to `f214389` (both arms, all six demo sets); PR #9 changes only the demo fleet schemas and the learned-grounding path, which the default (regex) path and ToolRet do not use. Both rules are reported below and the original keeps priority as the decision rule; no tolerances were changed.

## Results

Runner: `scripts/experiments/realfix_eval.py` (this branch: exact complete counts, per-request details, one built index per identical corpus, a chunked SQLite vector cache for the dense embedder, and a flush after every set; scoring and loadouts unchanged — verified: keyword results and per-request loadouts byte-identical to the earlier run). Raw: `evals/hybrid-default/keyword.json`, `evals/hybrid-default/hybrid.json`. Keyword = `realfix_eval.py` without `--dense`; hybrid = `--dense snowflake/snowflake-arctic-embed-m` (fastembed, CPU). All runs sequential on `cachyos-x8664`.

### ToolRet: complete@5 / complete@10 (keyword → hybrid), wins and losses

| Set | n | keyword @5 | hybrid @5 | Δ | keyword @10 | hybrid @10 | Δ |
|---|---|---|---|---|---|---|---|
| **Dev** ||||||||
| restgpt-tmdb | 54 | 46.3 | 44.4 | −1.9 | 57.4 | 61.1 | +3.7 |
| restgpt-spotify | 40 | 30.0 | 37.5 | +7.5 | 57.5 | 55.0 | −2.5 |
| taskbench-daily | 40 | 82.5 | 77.5 | −5.0 | 95.0 | 95.0 | 0.0 |
| ultratool | 200 | 26.0 | 24.5 | −1.5 | 46.0 | 46.5 | +0.5 |
| apigen | 200 | 75.0 | 85.0 | +10.0 | 81.5 | 90.5 | +9.0 |
| **Blind** ||||||||
| toolbench (0–199) | 200 | 35.0 | 34.5 | −0.5 | 48.0 | 45.5 | **−2.5** |
| toolbench (200–399) | 200 | 28.0 | 31.0 | +3.0 | 39.5 | 44.0 | +4.5 |
| toollens | 200 | 9.0 | 9.5 | +0.5 | 15.0 | 14.5 | −0.5 |
| reversechain | 200 | 5.5 | 6.0 | +0.5 | 6.0 | 9.0 | +3.0 |
| t-eval-step | 50 | 38.0 | 38.0 | 0.0 | 64.0 | 64.0 | 0.0 |
| autotools-music | 32 | 0.0 | 0.0 | 0.0 | 12.5 | 3.1 | **−9.4** |
| apibank | 101 | 38.6 | 41.6 | +3.0 | 43.6 | 50.5 | +6.9 |
| appbench | 32 | 50.0 | 62.5 | +12.5 | 65.6 | 87.5 | +21.9 |
| **Blind sum** | | **204.1** | **223.1** | **+19.0** | **294.2** | **318.1** | **+23.9** |

Blind sum complete@5 + complete@10: keyword **498.3**, hybrid **541.2** (**+42.9**).

Exact complete counts on the two sets that drop > 1.0 point at @10: `toolbench` 96 → 91 of 200 (losses 14, gains 9 at @10; at @5 70 → 69), `autotools-music` 4 → 1 of 32 (all three losses are 4-tool requests: keyword usually found the 4th tool at rank 6–10 only; at @5 both are 0). Recall:

| Set | keyword R@5 / R@10 | hybrid R@5 / R@10 |
|---|---|---|
| restgpt-tmdb | 65.1 / 73.5 | 65.0 / 75.0 |
| restgpt-spotify | 66.0 / 82.9 | 70.2 / 82.9 |
| taskbench-daily | 94.8 / 98.1 | 93.6 / 98.1 |
| ultratool | 46.5 / 65.0 | 44.6 / 66.4 |
| apigen | 79.4 / 84.9 | 88.5 / 93.5 |
| toolbench 0–199 | 52.8 / 63.0 | 54.9 / 62.8 |
| toolbench 200–399 | 48.0 / 58.0 | 53.1 / 62.7 |
| toollens | 36.7 / 43.8 | 36.2 / 46.3 |
| reversechain | 30.8 / 38.7 | 37.1 / 44.6 |
| t-eval-step | 70.7 / 87.0 | 71.7 / 88.8 |
| autotools-music | 46.2 / 69.2 | 40.8 / 56.0 |
| apibank | 57.1 / 65.3 | 61.0 / 72.6 |
| appbench | 71.6 / 82.3 | 82.6 / 95.3 |

Split by number of tools needed (complete@5 / complete@10, keyword → hybrid):

| Set | need 1 | need 2 | need 3 | need 4+ |
|---|---|---|---|---|
| toolbench 0–199 | 62.5/87.5→62.5/62.5 (8) | 43.4/57.4→43.4/54.3 (129) | 12.2/20.4→14.3/24.5 (49) | 21.4/35.7→7.1/28.6 (14) |
| toolbench 200–399 | 75.0/100→75.0/75.0 (4) | 36.5/49.6→40.9/55.5 (137) | 4.8/9.5→4.8/9.5 (42) | 5.9/17.6→5.9/29.4 (17) |
| toollens | 63.2/63.2→63.2/63.2 (19) | 10.8/21.6→16.2/32.4 (37) | 1.4/6.9→0.7/3.5 (144) | — |
| reversechain | — | 23.5/23.5→26.5/32.4 (34) | 2.0/2.7→2.0/4.7 (148) | 0/0→0/0 (18) |
| t-eval-step | 100/100→100/100 (1) | 100/100→100/100 (6) | 41.7/75.0→45.8/79.2 (24) | 10.5/36.8→5.3/31.6 (19) |
| autotools-music | — | — | 0/0→0/0 (2) | 0/13.3→0/3.3 (30) |
| apibank | 79.2/87.5→85.4/93.8 (48) | 2.6/5.3→2.6/7.9 (38) | 0/0→0/25.0 (12) | 0/0→0/0 (3) |
| appbench | 81.8/90.9→90.9/100 (11) | 50.0/58.3→50.0/83.3 (12) | 20.0/60.0→80.0/100 (5) | 0/25.0→0/50.0 (4) |

Demo dev recap: apigen +10.0/+9.0, spotify +7.5/−2.5, tmdb −1.9/+3.7, taskbench-daily −5.0/0, ultratool −1.5/+0.5 (dev, reported not decided on).

### Demo sets: complete@3 / complete@5 / complete@8 in tasks (keyword → hybrid)

| Set | n | @3 | @5 | @8 |
|---|---|---|---|---|
| heldout (dev) | 20 | 14 → 15 | 18 → 17 | 20 → 18 |
| tuned (dev) | 25 | 17 → 14 | 21 → 21 | 24 → 23 |
| blind | 25 | 17 → 19 | 21 → 22 | 23 → 24 |
| blind2 | 30 | 18 → 18 | 24 → 26 | 26 → 28 |
| blind3 | 30 | 24 → 22 | 28 → 28 | 29 → 29 |
| blind4 | 20 | 16 → 16 | 18 → 18 | 19 → 19 |

Split by needed tools (complete@5/@8 in tasks, keyword → hybrid): blind 1-tool 11/11→11/11 (11), 2-tool 8/9→8/9 (10), 3+ 2/3→3/4 (4); blind2 1-tool 12/12→13/13 (13), 2-tool 12/12→12/12 (15), 3+ 0/1→1/2 (2); blind3 1-tool 17/17→17/17 (19), 2-tool 8/8→8/8 (9), 3+ 1/2→1/2 (2); blind4 1-tool 12/12→12/12 (12), 2-tool 6/7→6/6 (7), 3+ 0/0→0/1 (1).

Pooled demo blind sets blind–blind4 (105 tasks): complete@5 **91 → 94 (86.7% → 89.5%, +2.86 pts)**, complete@8 **97 → 100 (92.4% → 95.2%, +2.86 pts)**; by task class (n): 1-tool (55) 54/54 → 55/55 at @5/@8 (+1.8/+1.8), 2-tool (41) 34/37 → 34/36 (0.0/−2.4), 3-tool (7) 2/5 → 4/7 (+28.6/+28.6), 4-tool (2) 1/1 → 1/2 (0.0/+50).

### `quiver eval` cross-check (resolver path)

With `QUIVER_HOME` under `.cache/` (persistent vector cache; `QUIVER_DENSE_BACKEND=none` vs `auto`), k=5 / k=8, planner whole-task loadout complete%:

| Set | keyword k=5 / k=8 | hybrid k=5 / k=8 |
|---|---|---|
| blind | 84 / 92 | 88 / 96 |
| heldout | 90 / 100 | 85 / 90 |
| tuned | 84 / 96 | 84 / 92 |

Identical to the runner (`realfix_eval.py`) on the same three sets, so `resolve_embedder` → `HybridRetriever` gives the same numbers the runner measures.

## Rule check and decision

**Original pre-registered rule** (this file, lines above):

- (a) summed ToolRet blind complete@5 + complete@10 not lower: 498.3 → 541.2 (+42.9) — **passes**.
- (b) no single ToolRet blind set drops more than 1.0 point at @5 or @10: **fails** — `toolbench` (0–199) @10 48.0 → 45.5 (−2.5; 96 → 91 of 200), `autotools-music` @10 12.5 → 3.1 (−9.4; 4 → 1 of 32).
- (c) no demo blind set drops more than one task at k=5 or k=8: **passes** — blind +1/+1, blind2 +2/+2, blind3 0/0, blind4 0/0 tasks.

**Decision (original rule):** fails (b) → **keep keyword (`settings.dense.backend: none`) as the default; `auto`/`fastembed` remain opt-in.** No default is flipped.

**New rule (AGENTS.md / docs/HANDOFF.md §5, PR #10; applied to this file's pre-registered outside sets):**

- Outside: summed complete@5 + complete@10 over the eight held-out ToolRet sets improves (+42.9) — passes; no single outside set drops more than 1.0 point at either k — **fails** on the same two sets (`toolbench` @10 −2.5, `autotools-music` @10 −9.4).
- Demo guard (blind–blind4 pooled, 105 tasks): pooled @5 +2.86 pts, @8 +2.86 pts, no block; no task-class collapse (worst: 2-tool class @8 −2.4 pts on n=41).

**Decision (new rule):** fails the outside single-set clause → **keep keyword default.**

Both rules agree: the `auto` (hybrid when fastembed is installed) default is not adopted. The `dense` extra and `auto` remain available as opt-in settings; PR #2's resolver, the vector-cache identity fix and the persistent eval cache are unchanged. The numbers are on record in `evals/hybrid-default/` and `STATUS.md`.
