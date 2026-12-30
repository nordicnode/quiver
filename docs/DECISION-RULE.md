# The default decision rule (size-aware)

This is the rule for future default decisions. It replaces the per-set "-1 point" check,
which treated a 14-request set and a 700-request set alike and so tripped on noise across
24 sets, many small.

**This rule applies to future decisions only.** The `fusion`, `split` and `named_cap`
evidence that was already seen (`evals/PREREG-decision-rule.md`, `evals/decision-rule/`,
`STATUS.md`) must **not** be re-decided under it: choosing the rule after seeing those
results would be post-hoc. New default changes are pre-registered and measured under the
rule below.

Implementation: `scripts/experiments/size_aware.py`, wired into the checker
`scripts/experiments/rule_check.py`. Synthetic demonstration:
`scripts/experiments/size_aware_demo.py`. Tests: `tests/test_size_aware_rule.py`.

## Decision inputs

Outside sets (ToolRet / ToolBench test sets; decides) measured through the decision-rule
harness `scripts/experiments/rule_eval.py`, which stores per-request complete@k results
(`q5`, `q10`) for every set and condition. The demo blind sets are a regression guard only
(below). Tune on dev sets only, pre-register the change in `evals/PREREG-*.md` before code,
and never adjust the rule or its tolerances after seeing results.

## Statistic per set

For set `s` and k in {5, 10}: requests are paired by index across the two arms (the harness
keeps the same order; a stored data hash guards it). `b_i`, `c_i` in {0, 1} are whether
request `i` has complete@k under main and the variant. The statistic is the paired
per-request difference in percentage points,

    delta(s, k) = 100 * mean_i(c_i - b_i).

## Paired bootstrap

- Resample requests with replacement inside the set (`n` draws per replicate), applying
  the **same resampled indices to both arms** so the pairing is kept.
- `B = 10,000` resamples, 95% percentile interval (2.5th and 97.5th percentiles, linear
  interpolation).
- Fixed root seed `20261230`; each test's generator seed is derived from
  `sha256(root, set name, k)`, so results are reproducible and independent of set order.
- Sets with zero variance are well defined: an all-zero difference gives the interval
  `[0, 0]`, an all-`-1` difference gives `[-100, -100]`.

## Conditions (variant against main)

**(a) Pooled sum improves.** With `S = sum_s (delta(s, 5) + delta(s, 10))`, resample requests
independently within each set (one draw per set shared by k=5 and k=10, both arms paired),
recompute `S` per replicate, and take the 95% percentile interval. The condition passes only
when the **lower bound is strictly above 0**. Ties (`[0, 0]`) do not pass.

**(b) No single set drops.** A set/k blocks when the upper bound of its paired bootstrap
interval lies strictly **below -1.0 percentage points**, i.e. the whole interval says the
set lost more than one point. Intervals that contain 0, or lie between -1 and 0, do not
block. One set or either k blocking fails the outside test.

**Multiple comparisons.** (b) runs `M = 2 * number of outside sets` one-sided tests per mode
(48 for the 24 keyword sets). Its blocking upper bound is the `1 - 0.05/M` percentile
(Bonferroni, family-wise alpha 0.05), about the 99.9th percentile. The 95% interval is still
printed for interpretation. The plain 95% interval is also used only for the single pooled
test in (a), which needs no adjustment.

**Small sets and edge cases.** There is no minimum-set-size cutoff: the bootstrap interval
is wide for a small set and narrow for a large one, which is the point. A 14-request set can
only block on a near-unanimous large drop (for example 5 or more of 14 requests lost), and
cannot block on a 1-request flip; a 2,000-request set detects a 0.5-point drop as real but
does not block it because it is inside the 1-point margin. Sets with `n < 20`, sets with
zero variance, and exact ties all follow the same arithmetic; there is no special case.
Missing or length-mismatched per-request results stop the check with no verdict.

## Demo guard (blocks only)

Unchanged: pool the demo blind sets (blind1–5, 135 tasks) and block if pooled complete@5 or
complete@8 drops more than 3.0 percentage points below main, or if any task class
(number of tools needed) collapses by more than 10.0 points. It stays as-is because it is
already one pooled test over all 135 tasks rather than a per-set test, and its class
buckets are small (12–55 tasks), where a bootstrap interval would itself be noise. The
demo dev sets (heldout, tuned) are sanity checks and take no part in the decision.

## Computational cost

Resampling is vectorised with numpy. One condition against baseline on the 24 fresh outside
sets (3,221 requests, k=5 and 10, `B = 10,000`, single CPU core) takes about 0.7 s, so a
full keyword + hybrid run of all four conditions adds a few seconds. `numpy>=1.26` is in the
`dev` extra (`pyproject.toml`); it is not a runtime dependency of `quiver`.
