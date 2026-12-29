# Pre-registration: named-server cap (written 2026-12-29, **after** the change)

**This file is post-hoc.** `AGENTS.md` requires pre-registration before code. The named-server
cap was specified as HANDOFF §4 item 2, implemented and opened as PR #4 before this
pre-registration was written; pre-registration before code was missed. This file states the
mechanism and the keep/drop rule now and reports every number measured through the gateway,
wins and losses, so the change can be judged on the same terms as the earlier items.

## Mechanism

HANDOFF §4 item 2 / the second tester's report §4.2(b): `Gateway.cap_per_server` lifted the
per-server cap entirely when the task named a server, so one named server could take every
slot. The new behavior is **opt-in behind `settings.named_server_cap` (default `false`)**:

- Flag on: a server the task names by its configured name gets
  `max(max_per_server, number of steps whose top tool is on that server)` slots instead of
  unlimited slots. Steps come from the planner's own decomposition and per-step ranking
  (`Planner.step_tops`, sharing `_step_search` with `_plan_main`; same `decompose` and
  `actions`, no new regex or word list). The named server's step-top tools lead the refill, so
  the cap cannot fill up with that server's other tools and drop the steps it is the top choice
  for. Other servers keep their slots and stay under the base cap. Configured-name matching is
  case-insensitive and no longer camel-splits the user's text: "GitHub" names the `github`
  server (it tokenised to `git hub` and missed). Only the server's configured name in the
  user's words relaxes the cap; learned app vocabulary is still not trusted for this.
- Flag off (the default): the code path is unchanged from main — the old lifting rule and the
  old tokenised configured-name match, byte-identical loadouts (verified below).
- Knobs: `settings.max_per_server` (default 60% of `max_tools`: k=3 → 2, k=5 → 3, k=8 → 5;
  0 turns the cap off) and `settings.named_server_cap` (default `false`). Documented in
  `docs/CONFIGURATION.md`. `docs/HOW-IT-WORKS.md` does not describe the per-server cap.

## Sets, metric, method

Measured through **`Gateway.find`** (not `Planner.plan`, which bypasses `cap_per_server`), as
the review finding asked. Runner: `scripts/experiments/named_cap_eval.py`; raw per-task
loadouts and comparisons: `evals/named-server-cap/main.json`, `branch-default.json`,
`branch-flag-on.json`, `summary.txt`. Keyword only (BM25, dense off), empty usage store,
`load=False`. Main baseline: `c6ca4ef` (`b71c34a` + the snapshot-statefile merge; no retrieval
changes). Branch: `named-server-cap` after rebasing onto `c6ca4ef`.

- **Demo dev**: `heldout` (20 tasks), `tuned` (25). **Demo blind**: `blind` (25), `blind2`
  (30), `blind3` (30), `blind4` (20). k = 3/5/8 (primary @5/@8). The packaged example
  requests (`src/quiver/data/demo_expansions.json`) are loaded through the gateway's
  expansions cache, the same catalog as `quiver eval`.
- **Real-server regression check** (never tuned): the 12 offline tasks from
  `evals/real-servers/suite.py` over `tests/data/real_servers_tools.json`, through
  `Gateway.find`, k = 5/8. Complete = every needed tool group has a tool in the loadout;
  groups = groups satisfied / 24.
- **Not ToolRet**: every ToolRet catalog has one server, and `scripts/toolret_eval.py` calls
  `Planner.plan` directly; the flag only alters gateway loadout selection, so ToolRet ranking
  numbers are unchanged by construction. Gateway-path main numbers are lower than planner-only
  `quiver eval` numbers because the gateway already applies the base per-server cap on main;
  main and branch are compared through the same `Gateway.find` path.

Commands:

```
PYTHONPATH=/path/to/main/src python scripts/experiments/named_cap_eval.py run --label main --out main.json
PYTHONPATH=src python scripts/experiments/named_cap_eval.py run --label branch-default
PYTHONPATH=src python scripts/experiments/named_cap_eval.py run --label branch-flag-on --named-server-cap
PYTHONPATH=src python scripts/experiments/named_cap_eval.py compare main.json branch-default.json
PYTHONPATH=src python scripts/experiments/named_cap_eval.py compare main.json branch-flag-on.json
```

Metric: **complete@k** (every needed tool in the loadout), recall secondary. Every number is
reported against main, wins and losses.

## Keep/drop rule

The rule from `evals/PREREG-real-server-fixes.md`, applied here:

Keep the change on by default only if
(a) summed blind complete@5 + complete@10 over the ToolRet blind sets is not lower than main,
(b) no single ToolRet blind set drops more than 1.0 point at @5 or @10, and
(c) no demo blind set drops by more than one task at k=5 or k=8.
Otherwise it ships opt-in behind its flag, and every number is reported either way.

For this change (a) and (b) are unchanged by construction (ToolRet bypasses the gateway cap).
(c) is the live test, plus the real-server suite as a regression check (no loss in complete or
group counts).

## Default parity (flag off): identical to main

`compare main.json branch-default.json`: **loadouts identical on 162/162 tasks at every k**
(150 demo tasks at k=3/5/8 and 12 real-server tasks at k=5/8; 0 differences, 0 changed
loadouts). Complete@k is identical to main on every set:

| Set | n | @3 | @5 | @8 |
|---|---|---|---|---|
| heldout (dev) | 20 | 13 (65.0%) | 17 (85.0%) | 20 (100%) |
| tuned (dev) | 25 | 16 (64.0%) | 19 (76.0%) | 24 (96.0%) |
| blind | 25 | 14 (56.0%) | 19 (76.0%) | 23 (92.0%) |
| blind2 | 30 | 15 (50.0%) | 23 (76.7%) | 26 (86.7%) |
| blind3 | 30 | 21 (70.0%) | 25 (83.3%) | 29 (96.7%) |
| blind4 | 20 | 15 (75.0%) | 17 (85.0%) | 19 (95.0%) |

Real-server: complete 5/12, groups 13/24 at @5; complete 8/12, groups 16/24 at @8 — identical
to main.

## Results: flag on vs main, demo sets, complete@k (main → flag on, delta in tasks)

| Set | n | @3 | @5 | @8 |
|---|---|---|---|---|
| heldout (dev) | 20 | 13 (65.0%) → 13 (65.0%) [0] | 17 (85.0%) → 15 (75.0%) [**−2**] | 20 (100%) → 20 (100%) [0] |
| tuned (dev) | 25 | 16 (64.0%) → 14 (56.0%) [**−2**] | 19 (76.0%) → 19 (76.0%) [0] | 24 (96.0%) → 24 (96.0%) [0] |
| blind | 25 | 14 (56.0%) → 13 (52.0%) [**−1**] | 19 (76.0%) → 17 (68.0%) [**−2**] | 23 (92.0%) → 23 (92.0%) [0] |
| blind2 | 30 | 15 (50.0%) → 16 (53.3%) [**+1**] | 23 (76.7%) → 22 (73.3%) [−1] | 26 (86.7%) → 26 (86.7%) [0] |
| blind3 | 30 | 21 (70.0%) → 19 (63.3%) [**−2**] | 25 (83.3%) → 25 (83.3%) [0] | 29 (96.7%) → 29 (96.7%) [0] |
| blind4 | 20 | 15 (75.0%) → 16 (80.0%) [**+1**] | 17 (85.0%) → 17 (85.0%) [0] | 19 (95.0%) → 19 (95.0%) [0] |
| **all 150** | 150 | **94 (62.7%) → 91 (60.7%) [−3]** | **120 (80.0%) → 115 (76.7%) [−5]** | **141 (94.0%) → 141 (94.0%) [0]** |

Wins/losses in tasks:
- @3: +1 blind2 ("Look up what the users said about the login outage in Slack, then file a Jira
  bug"), +1 blind4 ("Create a Jira story for dark mode and assign it to Ken"); −2 tuned
  (docker containers, GitHub file update), −1 blind (Slack pricing thread), −2 blind3
  (calendar focus block, Sentry timeout close).
- @5: **0 wins, 5 losses** — heldout −2 (Slack thread replies/reaction; "who is in the Slack
  workspace and DM the on-call engineer"), blind −2 (Slack pricing thread; Jira PAY-17),
  blind2 −1 (Sentry null avatar resolve).
- @8: **0 wins, 0 losses** — identical complete@8 on all six demo sets (9 loadouts still
  differ in order/contents without changing completeness).

Why the losses: at k=5 the base cap is 3. A task that names a server and needs more than 3
tools of that server (e.g. Slack: search messages + get thread replies + add reaction) is
trimmed to `max(3, steps)` = 3, and the freed slots go to unrelated servers. Main lifted the
cap for named servers, so it kept all 5 Slack tools. At k=8 the cap is 5 and no demo task loses
completeness; at k=3 (cap 2) named tasks are trimmed hardest.

## Results: flag on, real-server regression check (n=12)

- @5: complete **5/12 → 5/12**, groups **13/24 → 13/24**.
- @8: complete **8/12 → 8/12**, groups **16/24 → 16/24**.
- One task's loadout changed ("show the recent git history and whether the working tree is
  clean", which names `git`): main kept 7 git tools at k=8; flag on caps git at
  `max(5, 1) = 5` and fills with filesystem tools. That task was already incomplete on both
  (its needed `git__git_log` is missing either way); no completeness or group loss.

## How many tasks the cap can touch (flag on)

41 of the 150 demo tasks name a configured server in the user's words (same set at every k).
The new cap trims the planner's picks on **19** of them at k=3, **17** at k=5 and **13** at
k=8; the loadout differs from main on **17 / 15 / 9** tasks respectively (some trims coincide
with the base cap main already applied, e.g. camel-case "GitHub" names that main's tokenizer
missed). Real-server tasks: 4/12 name a server; the cap trims picks on **1** and the loadout
differs on **1**, at both k=5 and k=8.

## Sensitivity: flag on, same run without demo example requests

Through the same `Gateway.find` path without loading `demo_expansions.json` (fresh install):
heldout @3 8→7, @5 12→12, @8 14→13; tuned @3 16→13, @5 20→19, @8 24→24; blind @3 13→12,
@5 18→17, @8 21→21; blind2 @3 10→10, @5 17→16, @8 20→20; blind3 and blind4 unchanged at
@3/@5/@8; real-server complete/groups unchanged (5/12, 13/24 @5; 8/12, 16/24 @8). Same
pattern: losses at k=3/5, essentially none at k=8 (heldout −1 at @8). The cap touches 41/150
demo tasks; trims picks on 18/21/13 and changes loadouts on 15/18/9 at k=3/5/8.

## Check task before/after (demo fleet, BM25, k=8, default cap 5)

`search the codebase for TODO comments and open a GitHub issue listing them`: planner steps are
"search the codebase for TODO comments" (top tool `jira__jira_add_comment`, jira) and "open a
GitHub issue listing them" (top tool `github__list_issues`, github); GitHub tops 1 step, so its
cap is `max(5, 1) = 5`.

- **Default (flag off), same as main**: the camel-case "GitHub" spelling misses the configured
  name, so the ordinary cap applies: `github__list_issues, jira__jira_add_comment,
  jira__jira_search, github__add_issue_comment, github__get_issue, github__search_repositories,
  github__list_commits, sentry__search_events` — 5 github / 2 jira / 1 sentry. With the
  configured spelling `github` the old rule lifts the cap: `github__list_issues,
  jira__jira_add_comment, jira__jira_search, github__add_issue_comment, github__get_issue,
  github__search_repositories, github__list_pull_requests, github__list_commits` — 6 github /
  2 jira.
- **Flag on**: both spellings give 5 github / 2 jira / 1 sentry — the same list as main's
  "GitHub" spelling (`github__list_issues, jira__jira_add_comment, jira__jira_search,
  github__add_issue_comment, github__get_issue, github__search_repositories,
  github__list_commits, sentry__search_events`).

## Rule outcome and decision

- (a)/(b) ToolRet blind sets: unchanged by construction (the gateway cap does not apply to
  ToolRet's one-server catalogs or `Planner.plan`-based scripts).
- (c) demo blind sets: **fails at k=5** — `blind` drops 2 tasks (19→17, 76.0%→68.0%), which is
  more than the one task allowed; `blind2` drops 1 task (allowed); `blind3`/`blind4` drop 0.
  At k=8 all four blind sets are unchanged (0 drops). Dev: heldout @5 drops 2 tasks, tuned @3
  drops 2 tasks. Real-server regression: unchanged.
- **Decision (per the rule): the named-server cap ships default off behind
  `settings.named_server_cap` (`false`).** The default path is byte-identical to main (verified
  above on all 162 tasks at every k). Turning `named_server_cap: true` on in `quiver.yaml`
  gives the flag-on numbers in this file. The flag stays in PR #4 for Mikey's review; merging
  it changes no default behavior.
