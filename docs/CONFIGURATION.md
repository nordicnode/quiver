# Configuration

## Setup details

The short version is in the [README](../README.md#setup). The rest:

- **Install extras.** `pip install "quiver-mcp[dense] @ git+https://github.com/nordicnode/quiver"`.
  The `dense` extra adds a small local embedding model (CPU only) for hybrid search; without it
  Quiver searches by keyword. Keyword-only (`settings.dense.backend: none`) is the default: set
  `fastembed` (needs the extra) or `auto` (hybrid if installed, else keyword) in `quiver.yaml`,
  or set `QUIVER_DENSE_BACKEND`; a backend or model that cannot load warns once and falls back
  to keyword search.
- **Demo fleet.** `quiver search --demo "..."` (also `serve`, `status`, `expand`) uses ten
  built-in fake servers, so you can try Quiver with no config.
- **MCP gateway.** `quiver serve` runs over stdio; `quiver serve --http 127.0.0.1:8765` serves
  Streamable HTTP instead. In Claude Desktop the config file is `claude_desktop_config.json`,
  in Cursor `.cursor/mcp.json`. Use full paths there; if the app cannot find `quiver`, give the
  full path to the command too (`which quiver` prints it).
- **Model proxy, OpenAI format.** `quiver proxy --openai-upstream <base>` serves
  `/v1/chat/completions`; set `OPENAI_BASE_URL=http://127.0.0.1:8787/v1` and your own key in
  `OPENAI_API_KEY`. Quiver passes the key through.
- **Model proxy, Anthropic format** (for example Claude Code). `quiver proxy --upstream <base>`
  serves `/v1/messages`; set `ANTHROPIC_BASE_URL=http://127.0.0.1:8787` and
  `ANTHROPIC_AUTH_TOKEN=$YOUR_PROVIDER_KEY`. `--upstream` and `--openai-upstream` can be given
  together.
- **Where the upstream comes from.** The flag, else `QUIVER_OPENAI_UPSTREAM` / `QUIVER_UPSTREAM`,
  else the `proxy:` section of `quiver.yaml`.
- **Local servers** on their default ports: Ollama `http://localhost:11434/v1`, LM Studio
  `http://localhost:1234/v1`, llama.cpp server `http://localhost:9931/v1`, vLLM
  `http://localhost:8000/v1`. Use the port you started yours on.
- **Unreliable providers.** The proxy caps output length when the app sets no limit, cuts off
  a reply that starts repeating itself, retries failed requests with backoff (honouring
  `Retry-After`), queues requests with `--max-concurrency`, and switches to `--fallback` /
  `--openai-fallback` providers when one keeps failing. See
  [HOW-IT-WORKS.md](HOW-IT-WORKS.md#proxy-resilience).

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
    # inherit_env: [MY_VAR]        # stdio: extra variables to pass from Quiver's environment

settings:
  expose: loadout                  # loadout (recommended) | meta | all
  max_tools: 8                     # tools loaded per search
  max_per_server: 5                # at most this many slots per server, unless the task names it (default 60% of max_tools; 0: off)
  named_server_cap: false          # true: a named server gets max(max_per_server, steps it is top for), case-insensitive name match; off by default (evals/PREREG-named-server-cap.md)
  pinned: [github__get_me]         # tools that are always loaded
  dense: { backend: none }         # none (default) | fastembed (needs dense extra) | auto (if installed)
  result_budget_chars: 12000       # longer results are trimmed, with a handle to page through
  memo_ttl_s: 60                   # repeat read-only calls within 60 s answered from memory (0: off)
  call_timeout_s: 120
  warm_start: 5                    # preload this many of the project's favourite tools
  policies:                        # per-tool result shaping
    github__list_issues: { fields: [number, title, state, user.login], max_items: 30 }
  allow_flagged: [util__fmt@3f2a9c01]   # allow despite a HIGH safety finding (@: only that definition)
  pin_definitions: true            # hold a tool whose definition changed since approved (quiver approve)
  heartbeat_s: 30                  # liveness probe per upstream; dead ones reconnect with backoff

proxy:                             # quiver proxy (flags and environment variables win)
  openai_upstream: https://api.your-provider.com/v1   # OpenAI-compatible API
  # upstream: https://api.your-provider.com           # Anthropic-format API
  mode: auto                       # auto | native | pinned | inline
  trim_tool_results: false         # off by default; true trims oversized tool results in history before forwarding
  tool_result_budget_chars: 8000   # per-result character budget when trimming is on
```

`${VAR}` is expanded from the environment; an unset variable is an error that names where it
is used (a disabled server's variables need not be set). `${VAR:-default}` uses the default
when VAR is unset or empty, `${VAR-default}` only when unset. Values are type-checked.
Tool names are `<server>__<tool>`; a server name can't contain `__`. A tool whose name has
characters outside `[A-Za-z0-9_-]` gets a short hash suffix, so two tools never share a name.

**What a stdio server inherits.** The MCP SDK gives a stdio server only a minimal
environment (HOME, PATH, SHELL, TERM, USER, LOGNAME), so secrets in your shell don't reach
every server. Quiver adds back how to reach the network, never tokens: proxy settings
(`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`, lowercase too, `npm_config_*proxy`),
certificate authorities (`SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE`,
`CURL_CA_BUNDLE`, `NODE_EXTRA_CA_CERTS`, `NODE_USE_SYSTEM_CA`, `PIP_CERT`, `GIT_SSL_CAINFO`,
`npm_config_cafile`), package registries (`npm_config_registry`, `PIP_INDEX_URL`,
`PIP_EXTRA_INDEX_URL`, `UV_INDEX_URL`) and `TMPDIR`/`TMP`/`TEMP`, `LANG`, `LC_ALL`,
`LC_CTYPE`, `TZ`. Per server, `inherit_env: false` keeps only the minimal set,
`inherit_env: [NAME, ...]` adds names, and `inherit_env: true` passes everything (secrets
included). The server's `env:` applies on top. When a server fails to start or times out,
`quiver status` shows the real error and the last lines it wrote to stderr (which still go
to Quiver's stderr as before). `settings.project` and `settings.data_dir` override the two environment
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
| `QUIVER_LLM_BASE_URL`, `QUIVER_LLM_MODEL`, `QUIVER_LLM_API_KEY` | The model `quiver expand` uses to write example requests (required, or pass `--use-default-endpoint` for the free public one, a third party) |
| `QUIVER_UPSTREAM`, `QUIVER_OPENAI_UPSTREAM` | Proxy upstreams, same as `--upstream` and `--openai-upstream` |
| `QUIVER_UPSTREAM_KEY` | API key the proxy sends upstream; when unset, the client's own key is passed through |
| `QUIVER_DENSE_BACKEND` | Forces the dense backend: `fastembed`, `none`, or `auto` (hybrid when the `dense` extra is installed, else keyword). Overrides `settings.dense.backend`; the proxy `--dense` flag wins over both |
| `QUIVER_DENSE_MODEL` | Default embedding model when none is configured: a fastembed model name, or the folder of a model trained with `scripts/train_retriever.py` (see [TRAINING.md](TRAINING.md)) |
| `QUIVER_FUSION` | Planner evidence fusion: `rrf` (default, fixed-weight rank fusion) or `learned` (logistic weights in `src/quiver/data/fusion.json`; see `evals/PREREG-fusion.md`) |

## Commands

| Command | What it does |
|---|---|
| `quiver init [path]` | Writes a starter `quiver.yaml` (`--force` to overwrite) |
| `quiver status` | Connects to every server, shows tool counts, safety findings and repeated call sequences |
| `quiver search "task"` | Shows the tools Quiver would load for a task, and why (`-k`, `--json`). Reads tool lists from the catalog snapshot (below); `--refresh` reconnects to every server, `--max-age SECONDS` (default 600) sets how old a snapshotted list may be |
| `quiver expand` | Has an LLM write example requests for every tool, which improves search |
| `quiver serve` | Runs the gateway over stdio, or `--http HOST:PORT` for Streamable HTTP |
| `quiver proxy` | Runs the model proxy in front of your model API (flags below) |
| `quiver eval` | Runs the built-in retrieval benchmark (`-k`, `--dense`, `--no-examples`, `-c`); keyword by default, `--dense` or `settings.dense.backend`/`QUIVER_DENSE_BACKEND` selects fastembed/auto, and dense uses the persistent vector cache |

`serve`, `search`, `status`, `expand` and `eval` take `-c/--config`; the first four also take
`--demo` (a built-in fleet of ten fake servers, no setup needed).

**Catalog snapshot.** Starting every server for each `quiver search` takes seconds, so tool lists
are kept in `<data_dir>/catalog-snapshot.json` (file mode 0600 in a 0700 directory; concurrent
processes merge their entries under a lock). A running gateway writes it at startup and whenever a
server's tools change; `quiver search` writes it for the servers it had to start. Each server's
entry is keyed by a hash of its launch config (command, args, env, cwd, url, headers; never stored
in plain text), so changing a server's config makes `search` start that server again; so does an
entry older than `--max-age`, a change to `approvals.json` (for example after `quiver approve`),
or a change to `allow_flagged` / `pin_definitions`. Only the servers that need it are started.
Snapshotted definitions still go through the safety screen and the definition-pinning check on
every load, so a definition changed since approval is held as usual. `serve`, `proxy`, `status`
and `approve` always connect live.

### Known upstream issues

- **`mcp-server-sqlite`** (the reference SQLite server on PyPI) crashes at startup with the
  current `mcp` Python SDK (2.x); Quiver shows the server's own traceback. Install it with the
  1.x SDK until upstream fixes it: `pip install mcp-server-sqlite 'mcp<2'` (in its own virtual
  environment if Quiver shares one with `mcp>=2`, then point `command:` at that environment's
  `mcp-server-sqlite`).

## Proxy flags

There is no default provider. Give at least one upstream; each comes from its flag, else its
environment variable, else the `proxy:` section of `quiver.yaml`. With neither, `quiver proxy`
exits and shows an example. A request in a format with no upstream gets a 404.

| Flag | Default | Meaning |
|---|---|---|
| `--upstream URL` | none | Anthropic-format model API, served at `/v1/messages` (`/v1/messages` is appended) |
| `--openai-upstream URL` | none | OpenAI-compatible model API, served at `/v1/chat/completions` (`/chat/completions` is appended, so give the base that ends before it, usually `.../v1`) |
| `-c`, `--config` | `quiver.yaml` if present | Where to read the `proxy:` section |
| `--mode` | `auto` | `native`, `pinned` or `inline`; `auto` checks whether the upstream supports native and remembers it; see [HOW-IT-WORKS.md](HOW-IT-WORKS.md#the-model-proxy-quiver-proxy) |
| `--capability-cache PATH` | `~/.cache/quiver/upstreams.json` | Where `auto` remembers which upstreams support native mode (`''`: memory only) |
| `--host`, `--port` | `127.0.0.1`, `8787` | Where the proxy listens |
| `--allow-origin ORIGIN` | none | A web page origin allowed to call the proxy (repeatable); see below |
| `--allow-host NAME` | none | A DNS name the proxy is reached by, besides `localhost`, IP addresses and `--host` (repeatable) |
| `-k` | `8` | Tools loaded per search |
| `--core NAME ...` | none | Tools that are never held back |
| `--dense MODEL` | `$QUIVER_DENSE_MODEL`, else `snowflake/snowflake-arctic-embed-m` | Embedding model or trained-model folder, or `''` / `none` for keyword-only. With the `dense` extra installed the proxy searches hybrid by default; without it, it warns once and searches by keyword. `QUIVER_DENSE_BACKEND` can force `none`/`auto`/`fastembed`, and an explicit `settings.dense.backend` is used when `--dense` is absent |
| `--fallback URL` | none | Fallback Anthropic-format upstream (repeatable) |
| `--openai-fallback URL` | none | Fallback OpenAI-format upstream (repeatable) |
| `--max-concurrency N` | `0` (no limit) | Requests in flight per upstream; the rest wait in the proxy |
| `--default-max-tokens N` | `8192` | Output cap when the client sets none (`0`: none). Sent as `max_tokens` to Anthropic-format upstreams and as `max_completion_tokens` to OpenAI-format ones; an OpenAI-compatible server that refuses that field gets `max_tokens` instead (or no cap), and the proxy remembers which one it took in the capability cache |
| `--no-cache-breakpoints` | off | Native mode: don't add `cache_control` marks |
| `--trim-tool-results`, `--no-trim-tool-results` | off | Trim oversized tool results in the conversation history before forwarding upstream (both formats; see [HOW-IT-WORKS.md](HOW-IT-WORKS.md#tool-result-trimming-opt-in)). Opt-in until answer-accuracy evidence passes. Overrides `proxy.trim_tool_results` |
| `--tool-result-budget-chars N` | `8000` | Character budget for each trimmed tool result (markers included). Overrides `proxy.tool_result_budget_chars` |

`GET http://127.0.0.1:8787/quiver/stats` returns the proxy's counters.

### Web pages cannot use the proxy

The proxy runs on your machine and may hold your API key (`QUIVER_UPSTREAM_KEY`), so it
refuses requests a web page in your browser could send it:

- A model request must have `Content-Type: application/json` (otherwise `415`). A page can
  send a `text/plain` request to another site without asking; a JSON one needs a CORS
  preflight, which the proxy never grants.
- A request with an `Origin` header, or with `Sec-Fetch-Site` other than `same-origin` or
  `none`, comes from a web page and gets a `403`, unless its origin was given with
  `--allow-origin`.
- A request whose `Host` is a domain name other than `localhost`, `--host` or an
  `--allow-host` name gets a `403`. This stops DNS rebinding, where a page on a domain that
  resolves to `127.0.0.1` would otherwise count as the proxy's own origin.

Agent apps, SDKs and `curl` send JSON and no `Origin`, so they are not affected.
