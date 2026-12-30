# Instructions for coding agents working on Quiver

Start with `docs/HANDOFF.md` (current state and the ordered to-do list), then
`docs/HOW-IT-WORKS.md`.

## Standards (from the project owner, non-negotiable)

- Production quality. Fix problems at the root; no band-aids.
- No brittle regex or hand-written word lists to make cases pass. Prefer behaviour learned
  from data (tool schemas, example requests, usage logs, public datasets) or a principled
  mechanism.
- Every retrieval change is measured. Tune on dev sets only; confirm on held-out and blind
  sets that were fixed before the change. Pre-register in `evals/PREREG-*.md` before code.
- Shipping defaults is decided on outside benchmarks (ToolRet, ToolBench), never on our own
  sets. Size-aware rule (full design: `docs/DECISION-RULE.md`; applies to **future**
  decisions only — the already-seen fusion / split / named_cap results must not be
  re-decided under it):
  - Per outside set and k in {5, 10}, the statistic is the paired per-request complete@k
    difference in percentage points (variant minus main). Paired bootstrap resampling of
    requests within each set (same indices for both arms), B = 10,000, 95% percentile
    interval, fixed seed.
  - *Pooled (improves).* Summed complete@5 + complete@10 across the held-out outside sets
    must have its bootstrap interval's lower bound strictly above 0.
  - *No set drops.* A set/k blocks when the upper bound of its paired bootstrap interval is
    below -1.0 percentage points; the bound is the `1 - 0.05/M` percentile (Bonferroni over
    M = 2 × sets tests). Small sets are noisy and can only block on large consistent drops;
    large sets can be confident of a small drop without blocking inside the 1-point margin.
  - *Demo guard (blocks only).* Pool all demo blind sets (blind to blind4, about 105 tasks)
    and block a default only if the pooled set drops by more than 3% of tasks at k=5 or k=8
    or any single task class collapses (for example the 1-tool bucket). Unchanged.
  - Write the tolerances down before any run and never adjust them after seeing results.
- Report every number honestly, including losses. Never overclaim in the README.
- Defaults must run well on an ordinary CPU-only laptop. Budget for anything on by default:
  no GPU required; search model download about 150 MB or less; added RAM about 500 MB or
  less; query latency p50 about 50 ms or less on a 4-core laptop CPU (measured and reported
  in the PR).
- Heavier options (0.6B tool-tuned embedders, GPU paths) may exist only as opt-in extras,
  clearly labelled with their cost.
- Every PR that changes retrieval reports cost next to quality: model size, RAM, CPU
  latency.
- Quiver works with any model provider. Never add a default provider or a list of provider
  or model names; detect capabilities instead.
- Never commit API keys or secrets.

## Workflow

- One branch per change; small commits with clear messages; each bug fix with a test that
  fails before and passes after.
- Before every commit: `PYTHONPATH=src python -m pytest -q` and
  `ruff check src tests scripts` must both pass.
- Keep the README short and plain (concept, how it works, setup, benchmarks). Deep material
  goes in `docs/`. Add a dated entry to the top of `STATUS.md` for anything that lands.
- Keep CPU-heavy runs (embedding big catalogs, training) for a machine with a GPU.
