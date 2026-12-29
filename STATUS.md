# Quiver status report

Living report, updated as work lands. Newest first.

## 2026-12-29: v0.3.1

**Done**
- Two more blind sets, with the third written before any v0.3 change.
- Retrieval fixes from misses on blind set 2 and ToolRet: app words inside file names or
  URLs no longer count ("docker-compose.yml"); a step only inherits the app named in another
  step when no step names one; a literal only one app takes ("#design", "PAY-12") implies
  that app; phrase lexicon ("log into", "catch me up", "from X to Y"); prerequisite
  closure runs the moment a tool joins, skips readers that need the same ID, falls back to
  description overlap, knows ID aliases (thread_ts → messages), and prefers search tools
  when the request names something ("shows like Breaking Bad"); steps must fit the whole
  request (gate); detail fragments merge into their step; URLs and versions no longer split
  steps; the exact-name bonus only applies to specific names.
- Loop guard: tells the model when it repeats an identical call or hammers one tool.
- Outside benchmark (ToolRet), latency benchmark, batched query embeddings with numpy search.
- Proxy inline mode for Anthropic-format endpoints that ignore `defer_loading` (Agnes,
  resellers); tested end to end against Agnes.

**Measured**
- Blind set 3: 90% at 5 tools, 93% at 8 (plain search: 53% and 57%).
- ToolBench (13,862 tools, held out): 36.5% vs 33.0% at 5.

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
- 26 tests (unit, MCP end-to-end, proxy); ruff clean; CI workflow.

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
