# Pre-registration: learned grounding as the default (written 2026-12-30, before the blind run)

## Question

Should literal grounding be learned from the catalog (`QUIVER_GROUNDING=learned`,
`src/quiver/grounding.py`) by default instead of the hand-written patterns in
`src/quiver/signals.py` (`ENTITY_PATTERNS` / `ENTITY_PARAMS`)?

Background: in `evals/PREREG-real-server-fixes.md` §3 (amendment 1 and results) learned
grounding v2 won the outside ToolRet blind sets (+2.5 / +2.5 summed complete@5/@10) but
failed the rule on the demo blind sets (blind 68/76/84, blind2 57/80/93, blind3 70/87/97,
blind4 65/75/85 against main 68/84/92, 60/80/87, 80/93/97, 80/90/95). The stated cause: the
demo fleet's schemas declared values for only 7 of their parameters, so the learned grounder
had almost nothing to learn from while the patterns were written for the demo's phrasing
(times, `#channel`, `PR 87`).

These demo blind sets and the ToolRet blind sets have been seen before (v1/v2/v3 runs, and
the demo sets many times across the project), so this run is a confirmation, not a first
look. It is reported with that caveat.

## What changes (frozen before the blind run)

1. **Realistic example values in the demo fleet's schemas** (`src/quiver/demo.py`): every
   parameter that takes a value a request carries declares realistic `examples`, `default`,
   `enum` or `format` metadata in the schema, the way real MCP servers declare it (paths
   `src/index.ts`, files `package.json`, repo names `Hello-World`, branch `feature/checkout`,
   owner `octocat`, channel `#general` / `C01234567`, Slack thread timestamps
   `1700000000.123456`, Jira key `PROJ-123`, URL with `format: uri`, ISO dates/times in
   `2026-01-15T09:00` form, emails, Sentry issue ids, Docker image `nginx:latest`, port
   mappings `8080:80`, and so on). This is data for the learned grounder only: the keyword
   index, prompts and the regex path do not read schema examples. Verified that with the
   default regex grounding the demo eval numbers are unchanged (dev: heldout 70/90/100,
   tuned 68/84/96, and the demo blind numbers are re-checked to equal `evals/real-fixes/main.json`).
2. **Grounder correction** (`src/quiver/grounding.py`): the amendment-1 rule "a named value
   for a free-text parameter must be value-like" is now also enforced when a parameter
   declares plain-word examples. A word next to a parameter-name word ("project root",
   "release branch", "project folder") only grounds if the span is value-like; declaring an
   example such as `users` for a table name does not make every word before "table" a value.
   Found on the demo dev sets only (the learned grounder dropped tasks 16 and 18 at k=3 and
   two ultratool dev requests after realistic examples were added).

No regex or word list is added. The regex path, the keyword retriever and the prompts are
untouched. On the demo dev sets (keyword, k=3/5/8): heldout 75/90/100 (regex default
70/90/100), tuned 68/88/96 (default 68/84/96). On ToolRet dev (complete@5/@10): tmdb
46.3/57.4, spotify 30.0/57.5, taskbench 80.0/95.0 (default 82.5/95.0), ultratool 24.0/43.0
(default 26.0/46.0), apigen 75.0/81.5.

## Sets, metric and rule (unchanged from PREREG-real-server-fixes.md)

Keyword only (`--dense none`), `scripts/experiments/realfix_eval.py`.

- **Dev** (any knob may be chosen here; nothing is searched now — the variant is frozen):
  ToolRet restgpt-tmdb, restgpt-spotify, taskbench-daily, ultratool, apigen; demo
  `heldout` and `tuned`.
- **Blind** (run once with the frozen variant): ToolBench seed-7 requests 0–199 and 200–399;
  ToolLens, ReverseChain, T-Eval step, AutoTools music, API-Bank, AppBench at limit 200;
  demo blind, blind2, blind3, blind4.
- **Metric:** complete@5 and complete@10 on ToolRet (overall and split by tools needed);
  demo complete@3/5/8 (complete@5 and complete@8 decide the rule). Recall is secondary.
- Main's baseline is `evals/real-fixes/main.json` (measured before these changes).
- **Decision rule:** make learned grounding the default only if
  (a) summed ToolRet blind complete@5 + complete@10 is not lower than main,
  (b) no single ToolRet blind set drops more than 1.0 point at @5 or @10, and
  (c) no demo blind set drops more than one task at k=5 or k=8.
  If it passes: `QUIVER_GROUNDING` defaults to learned, and the regex patterns in
  `signals.py` are removed (keeping only generic helpers still used, e.g. app vocabulary,
  producer lookup, `is_read_only`). If it fails: the regex default stays, learned grounding
  stays opt-in, and all numbers are recorded here and in `STATUS.md`.

Raw numbers go to `evals/real-fixes/grounding-default-learned.json` for the learned run and
`evals/real-fixes/grounding-default-regex.json` for the unchanged-default check.

## Results and decision (2026-12-30)

Run once, keyword-only, after freezing the variant. Default (regex) demo numbers were
re-checked with the new schema metadata and are identical to `evals/real-fixes/main.json`
(demo blind 68/84/92, 60/80/87, 80/93/97, 80/90/95; dev heldout 70/90/100, tuned 68/84/96).

ToolRet blind, complete@5 / complete@10:

| Set | main | learned | Δ |
|---|---|---|---|
| ToolBench 0–199 | 35.0 / 48.0 | 37.0 / 47.5 | +2.0 / −0.5 |
| ToolBench 200–399 | 28.0 / 39.5 | 29.0 / 39.0 | +1.0 / −0.5 |
| ToolLens | 9.0 / 15.0 | 10.5 / 16.0 | +1.5 / +1.0 |
| ReverseChain | 5.5 / 6.0 | 5.5 / 7.0 | 0 / +1.0 |
| T-Eval step (50) | 38.0 / 64.0 | 36.0 / 64.0 | −2.0 / 0 |
| AutoTools music | 0.0 / 12.5 | 0.0 / 12.5 | 0 / 0 |
| API-Bank | 38.6 / 43.6 | 38.6 / 43.6 | 0 / 0 |
| AppBench | 50.0 / 65.6 | 50.0 / 65.6 | 0 / 0 |
| **Sum (c5 + c10)** | **204.11 / 294.19** | **206.61 / 295.19** | **+2.50 / +1.00 (+3.50)** |

Demo blind, complete@3 / @5 / @8 (tasks):

| Set | main | learned | Δ (tasks at 5 / 8) |
|---|---|---|---|
| blind | 68 / 84 / 92 | 76 / 88 / 92 | +1 / 0 |
| blind2 | 60 / 80 / 87 | 63 / 87 / 93 | +2 / +2 |
| blind3 | 80 / 93 / 97 | 63 / 87 / 93 | −2 / −1 |
| blind4 | 80 / 90 / 95 | 75 / 85 / 90 | −1 / −1 |

Rule check:
- (a) summed ToolRet blind complete@5 + complete@10: 498.30 → 501.80, **passes**.
- (b) no single ToolRet blind set drops more than 1.0 point at @5 or @10: **fails**
  (T-Eval step −2.0 at @5, one request of 50).
- (c) no demo blind set drops more than one task at k=5 or k=8: **fails** (blind3 −2 tasks
  at k=5).

**Decision: learned grounding stays opt-in (`QUIVER_GROUNDING=learned`); the regex default
and the patterns in `signals.py` stay.** The demo schema metadata and the named-value
grounder correction are kept for the opt-in learned path.
