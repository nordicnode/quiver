# Pre-registration: root fixes for the real-server misses (written 2026-12-29, before any code for them)

Origin: an outside tester ran Quiver on 8 real MCP servers (`evals/real-servers/`). Those 12
tasks have been read while designing these fixes, so they are a **regression check only**:
nothing below is tuned on them. Groundwork already committed (a2d5518): the captured tool lists
of the 8 servers (`tests/data/real_servers_tools.json`, 52 tools), an offline runner, a BM25
inverted index and a per-server reader cache (identical outputs, verified on the dev sets).

Each fix targets the general mechanism behind a miss, not the miss itself.

## Sets, metric, and what may be tuned where

All runs: `scripts/experiments/realfix_eval.py`, keyword mode (`--dense none` equivalent) unless
stated; complete@5 and complete@10 (every needed tool in the first k), recall@5/@10 secondary.
Demo sets: complete@3/@5/@8 through the planner with example requests (as `quiver eval`).

- **Train** (learning only, never scored): ToolRet-Training (`.cache/train_data/prepared.jsonl`,
  leakage-filtered against every ToolRet eval request, see its `prepare_report.json`).
- **Dev** (any knob may be chosen here): ToolRet restgpt-tmdb, restgpt-spotify, taskbench-daily
  (300), ultratool (200), apigen (200); demo `heldout` and `tuned`.
- **Blind** (run once per frozen variant, never used to choose): ToolBench seed-7 requests 0–199
  and 200–399; toollens, reversechain, t-eval-step, autotools-music, apibank, appbench (200);
  demo blind, blind2, blind3, blind4.

Main's numbers on every set were recorded before this file (`evals/real-fixes/main.json`,
measured at 5e3e43c + groundwork; dev numbers identical to 5e3e43c).

**Decision rule for every retrieval change** (each item is judged on its own, then all together):
keep it on by default only if (a) summed blind complete@5 + complete@10 over the ToolRet blind
sets is not lower than main, (b) no single ToolRet blind set drops by more than 1.0 point at
@5 or @10, and (c) no demo blind set drops by more than one task at k=5 or k=8. Otherwise it
ships default off behind its flag, and the numbers are reported either way.

## 1. Evidence absence → calibrated prior fallback (`QUIVER_FALLBACK`)

**Cause.** Retrieval has no notion of how much of the request the catalog explains; when no
word matches, the planner returns nothing.

**Design.**
- *Evidence share* of a request = Σ IDF of the request's content terms that occur in the
  catalog's index ÷ Σ IDF of all its content terms (a term the catalog never uses gets the
  maximum IDF). 0 means no lexical evidence; 1 means every word is known to the catalog.
- *Prior channel*, used when evidence is below the floor: a subword (character 3-gram, TF-IDF,
  cosine) match of the request against each tool's name, server name and description (the
  field-weighted backoff for words the catalog does not use), then usage counts from the
  user's own calls, then read-only tools first (with no evidence of intent, the safe and
  informative tools), spread across servers round-robin so a loadout chosen without evidence
  shows each server rather than one.
- *Floor*, calibrated on dev only: bucket dev requests by evidence share; per bucket, compare
  main's complete@5 / any-hit@5 with the prior channel's. The floor is the largest share at
  which the prior is at least as good as main. If the prior is never better at a share > 0,
  the floor is "share = 0 or main returned nothing".
- With dense or sparse on, those paths are evidence too: the prior only fills an empty fused list.
- Explain output says the loadout is a fallback and why ("no word of the request is used by any
  tool; showing the closest tools by spelling and one per server").

**Measured:** number of empty loadouts per set (main vs fix) and complete@k on those requests;
every set's complete@k must be otherwise unchanged (the channel is silent above the floor).

## 2. Set selection with need coverage and substitutability (`QUIVER_SUBSTITUTES`)

**Cause.** Each ranked list is filled tool by tool; near-duplicates of a picked tool (the same
action on another server or a variant of it) keep their full score and take the slots another
need's tool would have used. The per-server cap does not help when the duplicates are spread
over servers (the tester's retest: freed slots went to DeepWiki).

**Design.**
- A learned **co-need model** q(a, b) = P(b is needed | a is needed, b is a retrieved
  candidate), from public multi-tool "baskets": ToolRet-Training requests with their gold tool
  sets, candidates from BM25 over the training tool pool. Pair features, all computed from tool
  text and schema only: name-token cosine, description-token cosine (TF-IDF, fitted on the
  catalog at hand), same server/API group. Model: isotonic (pool-adjacent-violators) fit of
  co-need on a single learned similarity score (logistic regression over the features, fitted
  on train), with 2 pseudo-counts toward the base co-need rate. Shipped as a small JSON table.
- **Substitutability** ρ(a, b) = min(1, q(a, b) / q̄), where q̄ is the base co-need rate of
  candidate pairs: the lift of co-need. Below 1 means "picked instead of each other".
  Complements are never penalised (ρ capped at 1).
- **Selection:** each ranked list the planner draws from is re-ordered greedily by
  score(b) × Π over already-picked a of ρ(a, b) (picked = in the loadout so far), so a
  substitute of a picked tool waits behind the next tool that covers something else. The
  existing need-coverage (each step's best before any step's second) is unchanged.
- **Needs:** a fragment of the request becomes its own need when its own retrieval adds
  evidence the rest of the request does not: (variant B, chosen on dev against the current
  hand-listed action words, variant A) a fragment that names no catalog action word is still
  a separate step if its top-ranked tool is not among the top 5 of the step it would merge
  into. Variant chosen on dev only.
- Knobs that may be chosen on dev: none in the model (fit on train); whether the re-order
  applies to the whole-task list, step lists or both; variant A/B for needs.

**Measured:** all sets, with the multi-tool sets (ToolBench, ToolLens, ReverseChain, UltraTool,
TaskBench, demo) reported split by number of needed tools where the runner supports it.

## 3. Learned literal grounding (`QUIVER_GROUNDING`), replacing `ENTITY_PATTERNS`

**Cause.** Values in a request ("facebook/react", "PROJ-42", "2024-01-15", "#design") are only
recognised when a hand regex matches, and then mapped to parameters through hand-written
name lists; `facebook/react` matches the path regex and grounds to file tools.

**Design.**
- *Value shape* of a string: runs of upper / lower letters and digits collapsed to one class
  symbol each (digit runs keep their length up to 4), punctuation kept literally:
  `facebook/react` → `a/a`, `PROJ-42` → `A-99`, `2024-01-15` → `9999-99-99`.
- *What each parameter accepts*, learned from the schema: `default`, `examples`, `enum`,
  `const`; quoted values in the parameter's description (`e.g. "facebook/react"`); the JSON
  Schema `format` (its standard exemplars: uri, email, date, date-time, time, uuid, ipv4,
  hostname) and `pattern` (a span that fully matches the server's own pattern); the JSON type
  (integer → digits, number, boolean); values really passed in past calls (usage store, new
  `arg_shapes` table); and, for a parameter with none of these, the shapes of other
  parameters in the catalog that share its name tokens (naive Bayes over name tokens).
- *Grounding score* of a request span s for parameter p: log P(shape | p) − log P(shape | prose),
  with P(shape | prose) learned from the catalog's own descriptions with quoted values removed
  (add-one smoothing), times the shape's rarity across parameters (log N_params / n accepting).
  A span counts for p when the score is > 0. A span directly after or before a token of p's
  name ("port 8080", "issue 12", "orders table") counts when its shape is possible for p.
- Uses: (i) the planner's "takes this value" ranking path (replaces `affordance` + regex),
  (ii) a literal that only one server's parameters take names that server (replaces
  `_entity_apps`), (iii) `supplied` for prerequisite closure (replaces `ENTITY_PARAMS` and the
  bare-number regex), (iv) words inside a literal are not app mentions (replaces `_LITERAL`).
- No knobs: the path weight stays 0.5 (the current affordance path's weight).

**Measured:** all sets; plus the share of dev requests with at least one grounded span (kill
criterion from the inventions report: under 20% and no complete@5 movement means it is not
pulling weight, then it ships only if it removes regex at no loss).

## 4. "history" → git_log in keyword mode

No hand synonym will be added. Checked and reported: whether the usage lane and `quiver expand`
example requests cover it (expected: expand yes, the lane after use). No retrieval change.

## 5. CLI catalog snapshot (engineering, not a retrieval change)

Content-addressed snapshot of every upstream's tool list on disk
(`<data_dir>/catalog-snapshot.json`): keyed by a hash of each server's launch config; each
entry stores the tools, their content hash and the fetch time. `quiver search` uses fresh
entries (default max age 10 min, `--max-age`), connects only to servers that are missing,
stale or changed, and `--refresh` forces a reconnect. Invalidated by: a server config change
(hash), age, `--refresh`, and any change to `approvals.json` or the allow list (the screen
and approvals run on every load, so a snapshot can never bypass them). The gateway (`serve`,
`proxy`) stays live and only writes the snapshot. Tested: hit, miss, staleness, config change,
approvals change, corrupted file.

## 6. Model download progress (engineering)

The first dense run downloads the model silently for ~150 s. Print the model name, its
download size, the cache directory and progress (bytes) to stderr before and while it is
fetched; nothing printed when it is already cached.

## Amendment 1 (2026-12-29, grounding, before its second blind run)

Design details settled on dev only (ToolRet dev + demo heldout/tuned), each a correction of a
dev failure: shapes are compared at two levels (fine, coarse; a prefix level was tried and
dropped: snake_case enum values matched file names); a single-run token (`orders`, `USD`, `666`)
never grounds by shape (it looks like any word or number); digits for a numeric parameter count
as the JSON type only (supply a value, rank nothing); a named value for a free-text parameter must
be value-like (its shape rarer in the catalog's prose than under a uniform model); a span that is
itself the parameter's name, or made of server/tool-name words ("GitHub"), is not a value;
borrowing across parameter names needs parameters on two other servers (twin parameters of one
server are not independent evidence); the strength is the log-likelihood ratio alone.

**Disclosure.** A first frozen version (v1, before the last two corrections) was run once on the
demo blind sets: blind 68/76/84, blind2 57/80/93, blind3 70/87/97, blind4 65/75/85 (main 68/84/92,
60/80/87, 80/93/97, 80/90/95), i.e. it failed rule (c). Raw: `evals/real-fixes/grounding-v1.json`.
The corrections after it came from the demo *dev* sets (heldout, tuned) and ToolRet dev only, but
the v2 blind run below is no longer fully blind for the demo sets, and is reported as such.

v2 on dev (C@5/C@10): tmdb 46.3/57.4, spotify 30.0/57.5, taskbench 80.0/95.0 (main 82.5/95.0),
ultratool 24.0/44.0 (main 26.0/46.0), apigen 75.0/81.5; demo tuned @3/5/8 68/88/96 (main
68/84/96), heldout 75/90/100 (main 70/90/100). Frozen.

## Grounding result and decision (2026-12-29)

complete@5 / complete@10, keyword only; main → learned grounding v2 (raw: `evals/real-fixes/grounding-v2.json`).

| Set | main | learned v2 | Δ |
|---|---|---|---|
| ToolBench 0–199 | 35.0 / 48.0 | 37.0 / 48.5 | +2.0 / +0.5 |
| ToolBench 200–399 | 28.0 / 39.5 | 29.5 / 39.5 | +1.5 / 0 |
| ToolLens | 9.0 / 15.0 | 10.0 / 16.0 | +1.0 / +1.0 |
| ReverseChain | 5.5 / 6.0 | 5.5 / 7.0 | 0 / +1.0 |
| T-Eval step (50) | 38.0 / 64.0 | 36.0 / 64.0 | −2.0 / 0 (one request) |
| AutoTools music, API-Bank, AppBench | — | identical | 0 |
| Demo blind @3/5/8 | 68/84/92 | 68/76/84 | 0 / −2 / −2 tasks |
| Demo blind2 | 60/80/87 | 57/80/93 | −1 / 0 / +2 tasks |
| Demo blind3 | 80/93/97 | 70/87/97 | −3 / −2 / 0 tasks |
| Demo blind4 | 80/90/95 | 65/75/85 | −3 / −3 / −2 tasks |

Rule (a) passes (ToolRet blind sum +2.5 / +2.5), (b) fails (T-Eval −2.0 at @5, a single request
of 50), (c) fails (demo blind −2 to −3 tasks). **Decision: learned grounding ships opt-in
(`QUIVER_GROUNDING=learned`); the hand patterns stay the default.** The demo fleet's schemas
declare values for only 7 of their parameters, so there is almost nothing to learn from, while
the patterns were written for the demo phrasing (times, `#channel`, `PR 87`).

v3 (literal-named apps add to the word-learned app affinity instead of being used only when it is
empty; root cause of the real-server `facebook/react` miss, where the learned app vocabulary
counts "handle" as a filesystem word) is identical to v2 on every ToolRet set by construction
(one server per ToolRet catalog) and on the demo dev and blind sets (run once more:
68/76/84, 57/80/93, 70/87/97, 65/75/85).

Tried on dev and dropped: a binomial-significance test for the learned app vocabulary (a word
must be concentrated in a server beyond chance). It removes chance words on small catalogs
(the real servers' filesystem vocabulary loses "handle", "one", "clearly"...) but was mixed on dev
(ultratool −2.5/+2 with learned grounding; tmdb −1.9 and demo tuned −1/−3 tasks with the
patterns), so it was never run blind.

## Item 2 status (2026-12-29, end of session): not shipped, nothing run blind

- **Co-need model trained** (`scripts/train_substitutes.py`, table `src/quiver/data/coneed.json`,
  3,000 ToolRet-Training multi-tool requests, 68,157 candidate pairs, base co-need 0.084). Finding:
  co-need *rises* with text similarity (lift 0.67 below cosine 0.2 → 2.68 above 0.54): in public
  multi-tool requests similar tools are mostly complements (same API family), so text similarity
  cannot identify substitutes. Caveat: ToolBench requests are generated from tools of one API,
  which builds this correlation in.
- **Re-order by learned discount** (`QUIVER_SUBSTITUTES=1`, default off), dev only, C@5/C@10:
  tmdb 35.2/57.4 (main 46.3/57.4), spotify 30.0/57.5, taskbench 75.0/95.0 (82.5/95.0), ultratool
  29.0/48.5 (26.0/46.0), apigen 74.0/79.5 (75.0/81.5); demo heldout 75/90/100, tuned 68/88/96.
  Net loss on ToolRet dev → rejected on dev, never run blind.
- **Calibrated fusion** (second tester report §4.2: fixed-weight rank bonuses override much
  stronger lexical matches; app affinity weighted like the base ranking): planner refactored into
  `_candidates` / `features` / `_search` with `QUIVER_FUSION=learned` reading
  `quiver/data/fusion.json` — **WIP: the weights are not trained yet and the file does not exist**;
  the default (`rrf`) is unchanged and measured identical.
- Not started: smaller per-server cap for named servers; the second tester's 18 spot-check tasks
  as a regression set; need-splitting variant B.
