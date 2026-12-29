<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-wordmark-dark.svg">
    <img src="docs/assets/logo-wordmark.svg" alt="Quiver" width="300">
  </picture>
</p>

<p align="center">Give your AI agent the tools a task needs, not every tool you have.</p>

<p align="center"><a href="https://github.com/nordicnode/quiver/actions/workflows/ci.yml"><img src="https://github.com/nordicnode/quiver/actions/workflows/ci.yml/badge.svg" alt="CI"></a></p>

Quiver sits between an AI agent and your MCP tool servers. Every tool you connect adds its
description to the model's prompt, so a large setup makes each request bigger, costs more,
and gives the model more chances to pick the wrong tool. Quiver works out which few tools the
whole task needs, loads only those, and keeps long tool results short.

It works as an MCP server for apps like Claude Desktop and Cursor, and as a model proxy in
front of whatever model API your app already uses: hosted or on your own machine, in the
OpenAI or the Anthropic format. It is not tied to any model or provider.

## Quick start

Quiver needs Python 3.12 or newer. It is not on PyPI yet, so install it from GitHub:

```bash
pip install "quiver-mcp[dense] @ git+https://github.com/nordicnode/quiver"
```

The `dense` extra adds a small local embedding model (CPU only) for better search. Leave it
out for keyword search only.

Try it with no setup, using a built-in set of ten fake servers:

```bash
quiver search --demo "restart the web container and tell Slack"
```

### Use it as an MCP server

```bash
quiver init        # writes quiver.yaml; list your MCP servers in it
quiver status      # connects to each server and checks its tools
quiver serve       # runs Quiver over stdio (or: quiver serve --http 127.0.0.1:8765)
```

Then replace your servers in the app's config with Quiver alone. For Claude Desktop
(`claude_desktop_config.json`) or Cursor (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "quiver": {
      "command": "quiver",
      "args": ["serve", "-c", "/home/you/quiver.yaml"]
    }
  }
}
```

Use full paths here. If the app cannot find `quiver`, give the full path to the command too
(`which quiver` prints it).

### Use it as a model proxy

The proxy sits between your agent app and the model API. Your app keeps sending all of its
tools; Quiver holds most of them back and gives the model a search tool, which Quiver answers
itself. It works with any model API that speaks the OpenAI chat completions format
(`/v1/chat/completions`, which most providers and local servers offer) or the Anthropic
messages format (`/v1/messages`). There is no default: you tell it where to send requests.

```bash
quiver proxy --openai-upstream https://api.your-provider.com/v1
```

Point your app at Quiver instead of the provider and keep using your own key. Quiver passes
it through.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
export OPENAI_API_KEY=$YOUR_PROVIDER_KEY
```

For apps that use the Anthropic format, such as Claude Code, give an Anthropic-format
upstream with `--upstream` (on its own or together with `--openai-upstream`):

```bash
quiver proxy --upstream https://api.your-provider.com
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_AUTH_TOKEN=$YOUR_PROVIDER_KEY
```

Some upstreams, taken from each provider's own docs. Local servers are shown on their default
port; use the one you started yours on.

| Provider | Upstream |
|---|---|
| OpenAI | `--openai-upstream https://api.openai.com/v1` |
| Anthropic | `--upstream https://api.anthropic.com` |
| OpenRouter | `--openai-upstream https://openrouter.ai/api/v1` |
| Groq | `--openai-upstream https://api.groq.com/openai/v1` |
| Together AI | `--openai-upstream https://api.together.ai/v1` |
| Mistral | `--openai-upstream https://api.mistral.ai/v1` |
| DeepSeek | `--openai-upstream https://api.deepseek.com` or `--upstream https://api.deepseek.com/anthropic` |
| Ollama (local) | `--openai-upstream http://localhost:11434/v1` |
| LM Studio (local) | `--openai-upstream http://localhost:1234/v1` |
| llama.cpp server (local) | `--openai-upstream http://localhost:9931/v1` |
| vLLM (local) | `--openai-upstream http://localhost:8000/v1` |

The upstream can also come from `QUIVER_OPENAI_UPSTREAM` / `QUIVER_UPSTREAM` or the `proxy:`
section of `quiver.yaml`.

The proxy has three ways to add the tools it finds (`--mode`):

| Mode | What it does | When it is used |
|---|---|---|
| `native` | Uses the provider's own deferred tool loading | Anthropic-format upstreams that support it |
| `pinned` | Keeps the tool list fixed and runs found tools through one dispatcher tool, so the provider's prompt cache keeps working | Everything else, and always for the OpenAI format |
| `inline` | Adds found tools to the tool list | Only when you ask for it; each addition invalidates the prompt cache |

The default, `auto`, finds out which one fits: on the first request to an Anthropic-format
upstream it tries `native`, and if the upstream rejects or ignores deferred loading it answers
that same request with `pinned` instead, without your app noticing. It remembers the answer
for that upstream and model.

The proxy also deals with unreliable providers. It caps output length when the app sets no
limit, cuts off a reply that starts repeating itself, retries failed requests with backoff
(and waits as long as the provider's `Retry-After` asks), queues requests when you set
`--max-concurrency`, and switches to `--fallback` providers when one keeps failing.
`http://127.0.0.1:8787/quiver/stats` shows what it has done.

## How it works

1. You list your MCP servers once. Quiver connects to all of them, and your agent connects
   only to Quiver.
2. At the start of a task, the agent describes the whole task in plain words. Quiver splits it
   into steps and picks tools for every step, not just the first.
3. To pick, it combines keyword and meaning-based search, the app you name ("in Slack"),
   values in the request (`PROJ-42`, a URL, a `#channel`), and tools that supply an ID another
   tool needs ("move my meeting" also loads the tool that lists meetings).
4. Only those tools are added, and the list only grows during a conversation, so the model
   provider can reuse its cached copy of the prompt.
5. Long results are trimmed to a summary with a handle the agent can page through. Quiver
   also remembers, on your machine, which tools you use for which kind of request.

The details are in [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Benchmarks

All numbers below were measured on this repo's benchmarks. The task sets are small, so read
them as a guide, not a leaderboard. Full tables and method: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**Real agents, 28 unseen tasks.** A model worked through 28 multi-step tasks, written before
any tuning, against a set of fake tool servers. The model we tested with was DeepSeek V4
Flash. We count a task as
solved when the model called every tool it needed.

<p align="center">
  <img src="docs/assets/bench-tokens.svg" alt="Average input tokens per task: Quiver 12,173, tool-search gateway 20,719, all tools in the prompt 40,354" width="720">
</p>

| Setup | Tasks solved | Input tokens per task (average) | Turns (average) |
|---|---|---|---|
| Quiver | 86% | 12,173 | 6.8 |
| All tools in the prompt | 82% | 40,354 | 6.5 |
| Plain tool-search gateway | 86% | 20,719 | 8.0 |

With 28 tasks, one task is worth about 3.6 points, so accuracy is a tie. The result is the
token count: Quiver used about 3.3 times fewer input tokens than loading every tool.

**Earlier runs, 23 tasks, two free models.** The same kind of test on an older task set.

| Model | Setup | Tasks solved | Input tokens per task (average) |
|---|---|---|---|
| Nemotron (free) | Quiver | 91% | 11.3k |
| | All tools | 91% | 53.5k |
| | Tool-search gateway | 96% | 8.0k |
| free-ai | Quiver | 87% | 13.4k |
| | All tools | 87% | 35.7k |
| | Tool-search gateway | 78% | 11.2k |

Quiver always used far fewer tokens than loading every tool. Against a plain search gateway
the picture is mixed: with Nemotron, search solved one more task and used fewer tokens.

**Finding the right tools on an outside benchmark.** ToolRet's ToolBench set has requests over
13,862 tools, written by other people, and Quiver was never tuned on it. We checked two
separate slices of 200 requests each, with Quiver's keyword search only (no embedding model).
The table shows how often every tool a request needs was among the top 5 or top 10 results.

| Search | Top 5, requests 1-200 | Top 5, requests 201-400 | Top 10, requests 1-200 | Top 10, requests 201-400 |
|---|---|---|---|---|
| Quiver | 35.0% | 28.0% | 48.0% | 39.5% |
| Plain keyword search (BM25) | 34.0% | 27.0% | 45.0% | 37.0% |

At 5 tools the gap is one point, two requests out of 200, so on this outside set Quiver's
search currently does about as well as plain keyword search; at 10 tools it is a few points
ahead. A separate check on six other ToolRet sets that were never used for tuning found Quiver
tied with or behind BM25 at 5 tools on five of them. Quiver's gain shows up in whole tasks
run by an agent, as the same success rate with far fewer input tokens (above), not as a
better single search. Details: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#outside-benchmark-toolret).

**Prompt caching.** In pinned mode the tool list never changes during a conversation, so the
provider's prompt cache keeps working. In one session we watched, with DeepSeek as the
provider, about 90 to 98% of each turn's input was served from cache. That figure comes from the provider's dashboard for
a single session, not from a controlled benchmark.

To reproduce:

```bash
python scripts/agent_eval.py --tasks blind3     # agent runs; set AGENT_BASE_URL, AGENT_MODEL, AGENT_API_KEY
python scripts/toolret_eval.py --data .cache/toolret --tasks toolbench --limit 200 --dense none
python scripts/toolret_eval.py --data .cache/toolret --tasks toolbench --limit 200 --offset 200 --dense none
quiver eval                                     # built-in tool-finding benchmark
```

## Configuration

`quiver init` writes a commented `quiver.yaml`. Servers can be local commands (`command`,
`args`, `env`) or remote (`url`, `headers`), and `${VAR}` is read from your environment. Every
setting, environment variable and proxy flag is listed in
[docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Limitations

- Quiver is early, alpha software. Expect changes.
- The benchmarks use fake tool servers and a few dozen tasks. It has not yet been measured on
  a large set of real servers.
- Splitting a request into steps is tuned for English.
- When your app streams, the proxy passes text on word by word, but holds each tool call
  until it is complete, and the reply pauses while the proxy runs a tool search.
- The proxy only manages the tools your app sends, and only steps in when a request has 12 or
  more tools.
- Fallback providers must use the same format (Anthropic or OpenAI) as the request.
- In `auto` mode, while Quiver checks whether a new Anthropic-format upstream supports native
  loading, an upstream that does not support it costs extra upstream calls once, and a streamed reply
  to that first request arrives all at once instead of word by word.
- In pinned mode, the proxy keeps its record of each conversation in memory. After a restart,
  each conversation misses the cache once.
- `quiver expand` uses a free shared model by default, which may log what it receives. It only
  sends tool names and descriptions, never your data. Set `QUIVER_LLM_BASE_URL`,
  `QUIVER_LLM_MODEL` and `QUIVER_LLM_API_KEY` to use your own.

What has been done and what is next: [STATUS.md](STATUS.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
