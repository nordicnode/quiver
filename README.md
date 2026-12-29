# Quiver

**Give your agent the right tools for the whole task, not all of them.**

Quiver is an MCP gateway. You put all your MCP servers behind it. Your agent sees five small
meta-tools instead of hundreds of tool definitions, and Quiver loads exactly the tools a
task needs: every step of it, chosen together.

Most gateways do one search on what the agent typed and return the top hits. Multi-step
tasks break that, because the request is about several things at once ("read the CI logs,
fix the file, open a PR, tell Slack"). Quiver plans the whole task.

## Results

On a fresh blind set of 30 multi-step tasks (written before the changes it measures), Quiver
v0.3.1 puts every needed tool in a 5-tool loadout **90%** of the time; plain keyword search
manages 53%. On the public ToolRet benchmark's ToolBench catalog (13,862 tools, never tuned
on) it also beats plain search (36.5% vs 33.0% at 5 tools). See
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Earlier blind set (v0.2)

25 multi-step tasks over a 66-tool demo fleet. The tasks were written and committed before
any v0.2 tuning, and measured once on the frozen config (`src/quiver/evals_blind.py`).
"Complete" means every tool the task needs is in the loadout, which is what decides whether
an agent can finish.

| Setup | complete @3 | complete @5 | complete @8 | recall @5 |
|---|---|---|---|---|
| Plain keyword search (what most gateways ship) | 36% | 48% | 52% | 63% |
| Quiver v0.1 | 40% | 64% | 84% | 75% |
| **Quiver v0.2** | **60%** | **88%** | **92%** | **95%** |
| Quiver v0.2, keyword-only (no model download) | 68% | 84% | 92% | 91% |

End to end with a real (free) model on the same blind tasks, Quiver solved 87%, the same as
giving the model all 64 tools, using 62% fewer input tokens. A typical search gateway
solved 78%. On a second free model (Nemotron 3.5 Super), Quiver and all tools both solved 91% (79% fewer tokens), and a search gateway solved 96%, so accuracy gains over search are not consistent. Details and ablations are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). These
are small, synthetic sets: treat them as a regression suite, not a leaderboard. Reproduce with
`quiver eval` and `python scripts/agent_eval.py`.

## What makes it smart

- **Whole-task planning.** Splits the request into steps, retrieves per step and for the
  whole, then fills the loadout step by step so no step is left without a tool.
- **Hybrid retrieval.** BM25 with field weights plus a local embedding model
  (snowflake-arctic-embed-m via fastembed, no GPU), fused with reciprocal rank fusion.
- **Example requests per tool.** An LLM writes ten everyday ways to ask for each tool
  ("cancel tomorrow's standup" → `delete_event`). Cached and refreshed only when a tool
  changes. This was the biggest single gain (+10 points at 5 tools on the dev set).
- **App affinity.** "…in Slack", "the Jira ticket": tools of the app you name rank higher.
  Each server's vocabulary is learned from the catalog automatically.
- **Argument affordance.** URLs, emails, `#channels`, `PROJ-42`, "PR 87", file paths and
  times in the request are matched to the parameters that take them.
- **Prerequisite closure.** A write tool that needs an ID you didn't give (`event_id`,
  `thread_ts`, `ref`) brings the read tool that produces it ("move my meeting" →
  `list_events` + `update_event`).
- **It learns you.** Local SQLite memory of what you ran for which request: learned
  queries, tools that go together, what usually comes next. Scoped per project, so your
  game repo and your store repo each warm-start with their own favourites. No telemetry.
- **Self-healing calls.** Wrong tool name → Quiver finds the intended tool, loads it and
  says so. Missing arguments → the exact schema, plus which tool produces the missing ID.
  Upstream errors come back with the schema attached.
- **Pipelines (safe code mode).** `quiver_pipeline` runs several calls in one round trip
  and wires outputs into inputs (`"$1.result.0.event_id"`). Only the last result comes
  back. No code execution, so nothing to sandbox.
- **Result trimming.** Big results are cut to a budget with a summary and a handle;
  `quiver_result` pages or greps the full copy.
- **Safety screen.** Tool descriptions are checked for prompt-injection patterns ("ignore
  previous instructions", hidden `<IMPORTANT>` blocks, reading `~/.ssh`); high-risk tools
  are blocked.
- **Cache-friendly.** The loadout only ever grows during a session (append-only), so model
  prompt caches stay valid. Clients without `list_changed` can call any tool via
  `quiver_call`.

## Quick start

```bash
pip install 'quiver-mcp[dense]'     # or plain quiver-mcp for keyword-only
quiver init                          # writes quiver.yaml; add your servers
quiver status                        # checks every server, runs the safety screen
quiver expand                        # optional: example requests for every tool (free LLM by default)
quiver search "fix the failing CI and tell #eng"   # see the loadout it would pick
quiver serve                         # stdio MCP server; or --http 127.0.0.1:8765
```

Try it with no servers at all: `quiver search --demo "restart the web container and tell Slack"`.

Client config (Claude Code, Cursor, VS Code, Cline, Zed, ...):

```json
{ "mcpServers": { "quiver": { "command": "quiver", "args": ["serve", "-c", "/path/to/quiver.yaml"] } } }
```

### DeepSeek (and other Anthropic-format endpoints): the model proxy

DeepSeek supports deferred tool loading but leaves the search to the client. `quiver proxy`
is that search engine, sitting between your client and the model:

```bash
quiver proxy --port 8787             # upstream defaults to https://api.deepseek.com/anthropic
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
```

It marks the client's tools `defer_loading`, adds one search tool, answers the model's
searches itself with `tool_reference` blocks, and returns the first real answer. The client
sees nothing different, and the prompt cache survives because loading is append-only.

## Meta-tools

| Tool | What it does |
|---|---|
| `quiver_find_tools(task)` | Plans and loads the tools for the whole task |
| `quiver_call(tool, arguments)` | Calls any tool by name (for clients that don't refresh lists) |
| `quiver_pipeline(steps)` | Several calls in one go, with output wiring |
| `quiver_result(handle, offset, grep)` | Pages or searches a trimmed result |
| `quiver_catalog(server)` | Lists servers and tools, with health |

`expose: meta` keeps only these; `expose: all` passes everything through (for comparison).

## Configuration

See `quiver init`. Servers can be stdio (`command`, `args`, `env`), Streamable HTTP
(`url`, `headers`) or in-process. `${VAR}` is expanded from the environment. Data lives in
`~/.quiver` (`QUIVER_HOME`); `QUIVER_PROJECT` names the project profile.

## Status

v0.2, alpha. See [STATUS.md](STATUS.md) for what's done, what's next, and known limits.

## License

Apache-2.0
