# Configuration

## quiver.yaml

`quiver init` writes a starter file. Quiver looks for `quiver.yaml` or `quiver.yml` in the
current folder, then `~/.quiver/quiver.yaml`, unless you pass `-c /path/to/quiver.yaml`.

```yaml
servers:
  filesystem:                      # stdio server: command, args, env, cwd
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "${HOME}/projects"]
  github:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-github"]
    env: { GITHUB_PERSONAL_ACCESS_TOKEN: "${GITHUB_TOKEN}" }
  sentry:                          # Streamable HTTP server: url, headers
    url: https://mcp.sentry.dev/mcp
    headers: { Authorization: "Bearer ${SENTRY_TOKEN}" }
    # enabled: false               # keep a server in the file but skip it

settings:
  expose: loadout                  # loadout (recommended) | meta | all
  max_tools: 8                     # tools loaded per search
  pinned: [github__get_me]         # tools that are always loaded
  dense: { backend: fastembed, model: snowflake/snowflake-arctic-embed-m }   # or backend: none
  result_budget_chars: 12000       # longer results are trimmed, with a handle to page through
  memo_ttl_s: 60                   # repeat read-only calls within 60 s answered from memory (0: off)
  call_timeout_s: 120
  warm_start: 5                    # preload this many of the project's favourite tools
  policies:                        # per-tool result shaping
    github__list_issues: { fields: [number, title, state, user.login], max_items: 30 }
```

`${VAR}` and `${VAR:-default}` are expanded from the environment. Tool names are
`<server>__<tool>`. `settings.project` and `settings.data_dir` override the two environment
variables below.

| Setting | What `expose` means |
|---|---|
| `loadout` | Meta-tools plus the tools found so far, appended as they are found |
| `meta` | Only the meta-tools; everything else is called through `quiver_call` |
| `all` | Every upstream tool, no filtering (for comparison and debugging) |

## Environment variables

| Variable | Used for |
|---|---|
| `QUIVER_HOME` | Where Quiver keeps its data (default `~/.quiver`) |
| `QUIVER_PROJECT` | Which project's usage memory to use (default: the current folder's name) |
| `QUIVER_LLM_BASE_URL`, `QUIVER_LLM_MODEL`, `QUIVER_LLM_API_KEY` | The model `quiver expand` uses to write example requests |
| `QUIVER_UPSTREAM`, `QUIVER_OPENAI_UPSTREAM` | Default proxy upstreams, same as `--upstream` and `--openai-upstream` |
| `QUIVER_UPSTREAM_KEY` | API key the proxy sends upstream; when unset, the client's own key is passed through |
| `QUIVER_DENSE_MODEL` | Default embedding model when none is configured: a fastembed model name, or the folder of a model trained with `scripts/train_retriever.py` (see [TRAINING.md](TRAINING.md)) |

## Commands

| Command | What it does |
|---|---|
| `quiver init [path]` | Writes a starter `quiver.yaml` (`--force` to overwrite) |
| `quiver status` | Connects to every server, shows tool counts, safety findings and repeated call sequences |
| `quiver search "task"` | Shows the tools Quiver would load for a task, and why (`-k`, `--json`) |
| `quiver expand` | Has an LLM write example requests for every tool, which improves search |
| `quiver serve` | Runs the gateway over stdio, or `--http HOST:PORT` for Streamable HTTP |
| `quiver proxy` | Runs the model proxy (flags below) |
| `quiver eval` | Runs the built-in retrieval benchmark (`-k`, `--dense`, `--no-examples`) |

`serve`, `search`, `status` and `expand` take `-c/--config` and `--demo` (a built-in fleet of
ten fake servers, no setup needed).

## Proxy flags

| Flag | Default | Meaning |
|---|---|---|
| `--upstream URL` | `https://api.deepseek.com/anthropic` | Anthropic-format model API for `/v1/messages` |
| `--openai-upstream URL` | `https://api.deepseek.com` | OpenAI-format model API for `/v1/chat/completions` (`/chat/completions` is appended) |
| `--mode` | `auto` | `native`, `pinned` or `inline`; see [HOW-IT-WORKS.md](HOW-IT-WORKS.md#the-model-proxy-quiver-proxy) |
| `--host`, `--port` | `127.0.0.1`, `8787` | Where the proxy listens |
| `-k` | `8` | Tools loaded per search |
| `--core NAME ...` | none | Tools that are never held back |
| `--dense MODEL` | `$QUIVER_DENSE_MODEL`, else `snowflake/snowflake-arctic-embed-m` | Embedding model or trained-model folder, or `''` for keyword-only |
| `--fallback URL` | none | Fallback Anthropic-format upstream (repeatable) |
| `--openai-fallback URL` | none | Fallback OpenAI-format upstream (repeatable) |
| `--max-concurrency N` | `0` (no limit) | Requests in flight per upstream; the rest wait in the proxy |
| `--default-max-tokens N` | `8192` | Output cap when the client sets none (`0`: none) |
| `--no-cache-breakpoints` | off | Native mode: don't add `cache_control` marks |

`GET http://127.0.0.1:8787/quiver/stats` returns the proxy's counters.
