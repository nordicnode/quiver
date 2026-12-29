<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-wordmark-dark.svg">
    <img src="docs/assets/logo-wordmark.svg" alt="Quiver" width="300">
  </picture>
</p>

<p align="center">Give your AI agent the tools a task needs, not every tool you have.</p>

<p align="center"><a href="https://github.com/nordicnode/quiver/actions/workflows/ci.yml"><img src="https://github.com/nordicnode/quiver/actions/workflows/ci.yml/badge.svg" alt="CI"></a></p>

## What it is

Every tool you connect to an AI agent adds its description to every request. With many tools,
requests get large and expensive, and the model more often picks the wrong tool. Quiver sits
between your agent and its tools, works out which few tools the whole task needs, and loads
only those.

## How it works

```
                      ┌──────────── Quiver ────────────┐
  agent ── task ───▶  │ 1. split the task into steps   │ ──▶ the few tools it needs
  (or app → model)    │ 2. find tools for every step   │
                      │ 3. load only those             │ ◀── all your MCP servers
                      └────────────────────────────────┘
```

- The agent describes the whole task once. Quiver picks tools for every step, not just the first.
- It searches by keywords and meaning, and also uses the app you name ("in Slack"), values in
  the request (`PROJ-42`, a URL) and tools that supply a needed ID.
- The tool list only grows during a conversation, so the provider's prompt cache keeps working.
- Long tool results are cut to a summary the agent can page through.
- It remembers, on your machine, which tools you use for which kind of request.

Details: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Setup

Python 3.12 or newer. Not on PyPI yet, so install from GitHub:

```bash
pip install "quiver-mcp @ git+https://github.com/nordicnode/quiver"
# optional: hybrid search (keyword + a small local embedding model, CPU only)
pip install "quiver-mcp[dense] @ git+https://github.com/nordicnode/quiver"
quiver search --demo "restart the web container and tell Slack"   # try it, no setup
```

Search is keyword-only by default. With the `dense` extra installed, set
`settings.dense.backend: fastembed` (or `auto`, or `QUIVER_DENSE_BACKEND=fastembed|auto`) for
hybrid search; if the configured model cannot load, Quiver warns once and falls back to
keyword search.

### Option A: MCP gateway (Claude Desktop, Cursor, other MCP apps)

```bash
quiver init      # writes quiver.yaml
quiver status    # checks each server and its tools
```

List your servers in `quiver.yaml`:

```yaml
servers:
  github:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-github"]
    env: { GITHUB_PERSONAL_ACCESS_TOKEN: "${GITHUB_TOKEN}" }
```

Then replace your servers in the app's config with Quiver alone (use full paths):

```json
{ "mcpServers": { "quiver": { "command": "quiver", "args": ["serve", "-c", "/home/you/quiver.yaml"] } } }
```

### Option B: model proxy (any app that calls a model API)

Run Quiver in front of your model API. There is no default provider, so name yours:

```bash
quiver proxy --openai-upstream https://api.your-provider.com/v1
```

Point your app at Quiver and keep your own key; Quiver passes it through:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
export OPENAI_API_KEY=$YOUR_PROVIDER_KEY
```

For Anthropic-format apps such as Claude Code, use `--upstream` with `ANTHROPIC_BASE_URL` and
`ANTHROPIC_AUTH_TOKEN` instead. Upstreams from each provider's docs:

| Provider | Upstream flag |
|---|---|
| OpenAI | `--openai-upstream https://api.openai.com/v1` |
| Anthropic | `--upstream https://api.anthropic.com` |
| OpenRouter | `--openai-upstream https://openrouter.ai/api/v1` |
| Groq | `--openai-upstream https://api.groq.com/openai/v1` |
| Together AI | `--openai-upstream https://api.together.ai/v1` |
| Mistral | `--openai-upstream https://api.mistral.ai/v1` |
| DeepSeek | `--openai-upstream https://api.deepseek.com` or `--upstream https://api.deepseek.com/anthropic` |
| Local: Ollama, LM Studio, llama.cpp, vLLM | `--openai-upstream http://localhost:PORT/v1` (default ports 11434, 1234, 9931, 8000) |

The proxy only takes JSON requests from apps, not from web pages: a request a browser sends
from a site (with an `Origin`, or a `Host` that is a domain other than `localhost`) is refused,
so a page you visit cannot spend your API key
([how to allow one](docs/CONFIGURATION.md#web-pages-cannot-use-the-proxy)).

All settings, flags and environment variables: [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Benchmarks

**Whole tasks run by an agent.** A model worked through 28 multi-step tasks, written before
any tuning, against fake tool servers. A task counts as solved when the model called every
tool it needed.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-agent-dark.svg">
    <img src="docs/assets/benchmark-agent-light.svg" alt="Agent benchmark, 28 tasks, DeepSeek V4 Flash. Average input tokens per task: Quiver 12,173 (86% solved), plain search gateway 20,719 (86% solved), all tools in the prompt 40,354 (82% solved)." width="760">
  </picture>
</p>

| Approach | Tasks solved | Avg input tokens per task | vs all tools |
|---|---|---|---|
| **Quiver** | **86%** | **12,173** | **3.3x fewer** |
| Plain search gateway | 86% | 20,719 | 1.9x fewer |
| All tools in the prompt | 82% | 40,354 | baseline |

In plain words: Quiver used about 3.3 times fewer input tokens than loading every tool, and
solved as many tasks. One task is about 3.6 points here, so the success rates are a tie.

**Finding tools on an outside benchmark.** ToolRet's ToolBench set: 13,862 tools and requests
written by other people, never used to tune Quiver, keyword search only.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-search-dark.svg">
    <img src="docs/assets/benchmark-search-light.svg" alt="ToolRet ToolBench, keyword mode. Every needed tool in the top 5 / top 10: requests 1-200 Quiver 35.0% / 48.0%, plain BM25 34.0% / 45.0%; requests 201-400 Quiver 28.0% / 39.5%, plain BM25 27.0% / 37.0%." width="760">
  </picture>
</p>

| Requests | Quiver (top 5 / top 10) | Plain BM25 (top 5 / top 10) |
|---|---|---|
| 1-200 | 35.0% / 48.0% | 34.0% / 45.0% |
| 201-400 | 28.0% / 39.5% | 27.0% / 37.0% |

"Top 5" (complete@5) is the share of requests where every tool the request needs is in the
first 5 results. Quiver ties plain keyword search at 5 and is a few points ahead at 10; its
real gain shows in whole tasks, above.

Small, synthetic task sets: read these as a guide, not a leaderboard. Earlier runs, other
models, prompt-cache observations, speed and how to reproduce: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Limitations

- Early alpha software; expect changes.
- Measured on fake tool servers and a few dozen tasks, not yet on a large set of real servers.
- Splitting a request into steps is tuned for English.
- The proxy only steps in when a request carries 12 or more tools, and pauses a streamed reply
  while it runs a tool search.

More, including proxy and streaming details: [docs/HOW-IT-WORKS.md#known-limitations](docs/HOW-IT-WORKS.md#known-limitations).
Progress and plans: [STATUS.md](STATUS.md).

## License and contributing

Apache-2.0, see [LICENSE](LICENSE). Issues and pull requests are welcome; run `pytest` before
sending one.
