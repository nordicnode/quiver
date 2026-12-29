# Instructions for coding agents working on Quiver

Start with `docs/HANDOFF.md` (current state and the ordered to-do list), then
`docs/HOW-IT-WORKS.md`.

## Standards (from the project owner, non-negotiable)

- Production quality. Fix problems at the root; no band-aids.
- No brittle regex or hand-written word lists to make cases pass. Prefer behaviour learned
  from data (tool schemas, example requests, usage logs, public datasets) or a principled
  mechanism.
- Every retrieval change is measured. Tune on dev sets only; confirm on held-out and blind
  sets that were fixed before the change. Choose defaults on outside benchmarks (ToolRet,
  ToolBench), never on our own tuned sets. Pre-register in `evals/PREREG-*.md` before code.
- Report every number honestly, including losses. Never overclaim in the README.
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
