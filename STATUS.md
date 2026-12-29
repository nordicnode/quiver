# Quiver status report

Living report, updated as work lands. Newest first.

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
- 24 tests (unit, MCP end-to-end, proxy); ruff clean; CI workflow.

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
