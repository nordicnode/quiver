# How Quiver works

This page covers the internals: how tools are found, what the agent sees, how the model
proxy loads tools, and what the proxy does when a provider misbehaves. For setup, see the
[README](../README.md). For numbers, see [BENCHMARKS.md](BENCHMARKS.md).

## Finding the tools for a task

Most gateways run one search on what the agent typed and return the top hits. Multi-step
tasks break that, because one request is about several things at once ("read the CI logs,
fix the file, open a PR, tell Slack"). Quiver plans the whole task instead.

- **Whole-task planning.** The request is split into steps. Quiver retrieves tools per step
  and for the request as a whole, then fills the loadout step by step so no step is left
  without a tool. Detail fragments ("with the logs attached") are merged into their step,
  and a step must fit the whole request to count. With `QUIVER_SPLIT=1` (off by default), a
  fragment with no catalog action word stays its own step when its keyword top tool is
  outside the top 5 of the step it would merge into; it won on ToolBench but lost on
  T-Eval step at 10, so it is opt-in (see `evals/PREREG-splitting.md`).
- **Hybrid retrieval.** BM25 with field weights and an everyday-words lexicon, plus a local
  embedding model (snowflake-arctic-embed-m via fastembed, CPU only), fused with reciprocal
  rank fusion (k=20). Quiver runs keyword-only by default; with the `dense` extra installed,
  `settings.dense.backend: fastembed` (or `auto`, or `QUIVER_DENSE_BACKEND`) turns on hybrid.
  An optional
  cross-encoder reranker exists but is off by default: it gave no gain once example requests
  were on and was about 6x slower on CPU.
- **Evidence fusion.** Each search combines its candidates from the base ranking, the BM25
  score relative to the best match, the app the request names, the app the task names, and
  the values in the request. By default the paths are fused with fixed-weight rank fusion;
  `QUIVER_FUSION=learned` scores them with a logistic model fitted on dev sets
  (`scripts/train_fusion.py`, weights in `src/quiver/data/fusion.json`). On the
  pre-registered blind run the learned weights matched or beat the default on ToolRet (+3.5
  summed complete@5+@10) but lost on the demo blind sets, so they stay opt-in
  (`evals/PREREG-fusion.md`).
- **Example requests per tool.** `quiver expand` has an LLM write ten everyday ways to ask for
  each tool ("cancel tomorrow's standup" for `delete_event`). They are cached by tool
  fingerprint and only regenerated when a tool changes. This was the largest single gain on
  the dev set (+10 points at 5 tools).
- **App affinity.** "...in Slack", "the Jira ticket": tools of the app you name rank higher.
  Each server's vocabulary is learned from the catalog. A literal only one app uses
  (`#design`, `PAY-12`) implies that app. App words inside file names or URLs
  (`docker-compose.yml`) do not count.
- **Argument affordance.** URLs, emails, `#channels`, `PROJ-42`, "PR 87", file paths and times
  in the request are matched to the parameters that take them.
- **Prerequisite closure.** A write tool that needs an ID you did not give (`event_id`,
  `thread_ts`, `ref`) brings in the read tool that produces it, so "move my meeting" loads
  `list_events` as well as `update_event`. It knows common ID aliases and falls back to
  description overlap.
- **Usage memory.** A local SQLite store records what you ran for which request: learned
  queries, tools that go together, what usually comes next. It is scoped per project
  (`QUIVER_PROJECT`, or the folder name), so each repo warm-starts with its own favourites.
  Nothing leaves your machine.

## What the agent sees (`quiver serve`)

With `expose: loadout` (the default), the agent's tool list starts with Quiver's meta-tools.
Tools found for a task are appended in a stable order. The list only grows during a session,
so a provider's prompt cache stays valid. Clients that honour `list_changed` see new tools
appear; others call them through `quiver_call`.

| Tool | What it does |
|---|---|
| `quiver_find_tools(task)` | Plans and loads the tools for the whole task |
| `quiver_call(tool, arguments)` | Calls any tool by name (for clients that don't refresh their tool list) |
| `quiver_pipeline(steps)` | Several calls in one round trip, wiring outputs into inputs (`"$1.result.0.event_id"`); only the last result comes back. No code runs, so there is nothing to sandbox |
| `quiver_result(handle, offset, grep)` | Pages through or searches a trimmed result |
| `quiver_catalog(server)` | Lists servers and tools, with health |

`expose: meta` shows only these tools. `expose: all` passes every upstream tool through, for
comparison and debugging.

Other gateway behaviour:

- **Self-healing calls.** A wrong tool name is matched to the intended tool, which is loaded
  and named in the reply. Missing arguments come back with the exact schema and the tool that
  produces the missing ID. Upstream errors come back with the schema attached.
- **Result trimming.** Results over `result_budget_chars` are cut to a summary plus a handle
  for `quiver_result`. Per-tool `policies` can keep only chosen fields.
- **Read-only memo.** An identical call (same canonical arguments) of a read-only tool within
  `memo_ttl_s` (default 60 s) in one session returns the remembered result with a note.
  Read-only means the server's `readOnlyHint` when it gives one, otherwise a read-verb check
  on the name. Any other call clears the session's memo; errors are never stored.
- **Loop guard.** The model is told when it repeats an identical call or hammers one tool.
- **Upstream supervision.** `quiver serve` supervises each upstream connection: a heartbeat
  probe notices a server that died, a `subscriptions/listen` (or handshake-era notification)
  listener refetches tools when they change, and a dead server is reconnected with backoff.
  One-shot CLI commands (`search`, `status`, `approve`, `expand`) connect once without the
  supervisor and close on exit, since they only need the current tool lists and status.
- **Safety screen.** Two layers against tool poisoning:
  - *The model sees a rebuilt view, not the upstream's text.* Hidden code points (zero-width
    characters, bidi controls, Unicode tag characters) are removed, text is NFKC-normalised,
    and every description (the tool's and each schema node's) is cut before the first
    sentence carrying a risk signal. Search answers, tool lists and error hints only ever
    contain this view; the same view is what gets indexed and sent to `quiver expand`.
  - *Detection is a secondary risk signal.* Every string of the definition is screened:
    description, title, annotations, and every node of the input and output schemas
    (nested descriptions, titles, defaults, enums, examples, property names). The signals
    are structural: hidden characters (and any ASCII smuggled in tag characters, decoded),
    markup elements no renderer knows (`<IMPORTANT>`, `<system ...>`), paths into a home
    directory or dotfile, prose where a value belongs, a description naming another
    server's tool. A HIGH finding blocks the tool until you allow it (`allow_flagged`);
    `quiver status` lists every finding and where it is. On the 13,862 ToolBench tool
    definitions the screen blocks 2 (both name a JSON path like `.member/id`).
  - *Definitions are pinned (trust on first use).* The first definition seen of each tool is
    recorded in `approvals.json` in the data directory (description, title, annotations,
    input and output schemas). If a server later serves a different definition, at startup
    or mid-session, the tool is held out of every loadout and `quiver status` shows what
    changed (text, added/removed/changed schema nodes, annotation flips such as
    `readOnlyHint`). `quiver approve <tool>` accepts the new definition.
    `pin_definitions: false` turns this off.
  - `allow_flagged: [server__tool@<fingerprint prefix>]` allows a tool despite a HIGH
    finding. With the `@` part (shown by `quiver status`) the allowance covers only that
    exact definition; without it, any version passes the screen (but changes are still held).
  - Detectors reduce risk; they are not a guarantee. An instruction written as an ordinary
    sentence carries no structural signal. `security.register_detector` takes a learned
    classifier if you want one.

## The model proxy (`quiver proxy`)

The proxy sits between an agent app and the model API rather than between the agent and its
MCP servers. It works with any model API in either of two wire formats: `/v1/messages`
(Anthropic format) forwards to `--upstream`, and `/v1/chat/completions` (OpenAI format, which
most providers and local servers speak) forwards to `--openai-upstream`. There is no default
provider: you name at least one upstream, and a request in a format you gave no upstream for
gets a 404 saying which flag is missing. When a request carries 12 or more tools, the proxy keeps all but the `--core` tools
out of the prompt, adds one search tool, answers the model's searches itself with the Quiver
planner, and returns the first real answer. The client never sees the search turns. Requests
with fewer tools pass straight through.

Three ways to load what the search found (`--mode`):

| Mode | What it does | When it is used |
|---|---|---|
| `native` | Uses the provider's own deferred tool loading | Anthropic-format upstreams that support it |
| `pinned` | Keeps the tool list fixed and runs found tools through one dispatcher tool, so the provider's prompt cache keeps working | Everything else, and always for the OpenAI format |
| `inline` | Adds found tools to the tool list | Only when you ask for it; each addition invalidates the prompt cache |

The default, `auto`, tries `native` on the first request to an Anthropic-format upstream and,
if the upstream rejects or ignores deferred loading, answers that same request with `pinned`
instead, without the app noticing. It remembers the answer per upstream and model. In more
detail, per mode:

- **native**: tools are marked `defer_loading` and loaded with `tool_reference` blocks. Works
  with Anthropic-format upstreams that support deferred loading; the provider keeps the prompt
  cache valid. In this mode the proxy also adds
  `cache_control` breakpoints (never more than four counting the client's own; turn off with
  `--no-cache-breakpoints`).
- **pinned**: the tools array sent upstream never changes. It holds the search tool, a
  `quiver_call(name, arguments)` dispatcher and the core tools. Found tools arrive as slim
  schemas in the message stream. Each `quiver_call` is validated against the real tool's JSON
  Schema; a bad call gets the errors and the schema and is retried inside the proxy. The
  client only ever sees normal calls of its real tools. A content-addressed ledger remembers
  exactly what the upstream saw, hidden search turns included, so the next turn is replayed
  byte for byte and the prompt cache keeps hitting. This is the mode for providers without
  deferred loading, local models, and every `/chat/completions` endpoint.
- **inline**: found tools are appended to the tools array. Explicit only, because it costs a
  full prompt-cache rewrite on every load.

`/chat/completions` always uses pinned. For `/v1/messages`, `auto` (the default) finds out
whether the upstream supports native mode by trying it, rather than guessing from the host
name:

- While an upstream and model pair is unknown, a request that would defer tools is sent
  natively and checked. Native is confirmed when a request carrying `tool_reference` blocks
  comes back and calls only tools that were loaded.
- The upstream **rejects** deferred loading when it answers the native request with a 4xx
  (an unknown `defer_loading` field or `tool_reference` block). Because a 4xx can also mean a
  bad key or model name, the proxy answers the same request in pinned mode: if that succeeds,
  native is marked unsupported; if it fails too, the client gets that error and nothing is
  learned.
- The upstream **ignores** deferred loading when the model calls a deferred tool that no
  search loaded: the upstream must have shown it the tool's schema. Native is marked
  unsupported.
- On either failure the request is answered in pinned mode before anything reaches the
  client. A streamed request is held back during the check and released once it passes, so
  the client never sees the failed try; once the answer is known, streams are live from the
  start.
- The result is kept per upstream URL and model, in memory and in
  `~/.cache/quiver/upstreams.json` (`--capability-cache PATH`, or `''` for memory only).
  Entries older than a week are checked again. A request that ends without a search leaves
  the pair unknown, and the next one checks again.

`--mode native|pinned|inline` skips the check. Tools are serialised canonically (sorted keys,
core tools sorted by name), so equal catalogs give equal bytes.

### Tool-result trimming (opt-in)

The gateway trims results before the model sees them; the proxy never sees the gateway's
output, so a large tool result in the app's history would otherwise ride along in every later
upstream request. With trimming enabled, the proxy trims oversized tool-result text on the
way out, in both wire formats: `tool_result` blocks in user messages (`/v1/messages`) and
`role: "tool"` messages (`/v1/chat/completions`). **It is off by default** so the proxy
forwards the conversation byte-for-byte as before; turn it on with `--trim-tool-results` or
`proxy.trim_tool_results: true` in `quiver.yaml`. Nothing else is touched when it is on:
text messages, assistant messages, tool calls, results under the budget
(`proxy.tool_result_budget_chars`, 8000 characters) and binary `tool_result` blocks pass
through unchanged.

What a trim keeps is relative to the user's task (the latest user text before that result):

- **JSON stays JSON.** Lists keep the first and last items and the items whose tokens match
the query best; huge objects keep their fields and trim large values in place (strings are
split into chunks and scored like lines). Every list/dict that loses material gets a marker
item, and the root gets a `_quiver_trimmed` marker with the omitted character count.
- **Text keeps head, tail and relevant lines.** Lines are scored by IDF-weighted overlap of
the query's tokens (the `quiver.text` tokenizer, no word lists). A long single line (minified
HTML, JSON that does not parse) is split at whitespace into chunks and treated the same way.
Every gap is replaced by an inline marker that names what was cut and how much of the whole
was cut, so the model can tell what is missing and can still answer count questions:
`[quiver: tool result trimmed; 194 of 400 lines (10,160 chars) omitted; 21,089 chars original,
budget 1,200]`. Trimmed list markers say `K of N items omitted`, chunked single lines
`K of N chunks (M chars) omitted`, omitted dict fields `K of N fields omitted`. The output
is never longer than the budget.

The trim is deterministic and prompt-cache-safe. The query for a result is the user text
before it, not anything after it, so appending later turns never changes the bytes of earlier
messages; the same conversation trims to the same characters every time. Trimming happens on
the copy sent upstream: the app's history is not mutated, and the pinned-mode ledger keys
and replays from the client's original messages, so its byte-for-byte replay (and the
provider's prompt cache) still holds. Enable it with `--trim-tool-results` and set the budget
with `--tool-result-budget-chars N`, else `proxy.trim_tool_results` and
`proxy.tool_result_budget_chars` in `quiver.yaml`. Streamed requests get the same trimmed
history as non-streamed ones. `/quiver/stats` counts `tool_results_trimmed` and
`tool_result_chars_saved`.

Answer-accuracy evidence before any default flip (its own pre-registered PR) is in
`evals/PREREG-tool-trim.md`; the fixture check (needed value survives at the default budget
in all four realistic payloads) is `tests/test_proxy_trim.py::test_realistic_payloads_answer_survives_trimming`.

## Streaming

When the app asks for a stream (`"stream": true`), the proxy passes the answer on while the
model writes it, in the same format the app asked for (Anthropic events or OpenAI chunks).
Text and thinking go out at once. A tool call is held until it is complete: a search or
dispatch call meant for the proxy is answered inside it and the model carries on in a new
request, while a call of one of the app's tools is handed on whole. The app sees one message
throughout: text written before a search stays, and what comes after continues the same
message. A request that fails before anything was sent gets an ordinary HTTP error; one that
fails after ends the stream with an error event. Requests without `stream` are answered in one
piece, as before.

## Proxy resilience

- The upstream is always streamed and read back into one message, with separate timeouts for
  connecting, the first byte, gaps between chunks, and the whole request.
- **Retries** use exponential backoff with jitter and honour `Retry-After` and
  `retry-after-ms`. A 429 is treated as a concurrency limit (short wait) when the provider's
  rate-limit headers show quota left or its error names concurrency, otherwise as a rate
  limit (long wait, or until the reset header). 5xx, 408, timeouts and dropped streams are
  retried; other 4xx are not. Nothing is retried once output has been handed on to the app.
- **Concurrency queue.** `--max-concurrency N` caps requests in flight per upstream; the rest
  wait in the proxy instead of failing at the provider.
- **Circuit breaker and fallbacks.** After 5 failed attempts an upstream is skipped for 30 s,
  then tried again with one request. `--fallback` (Anthropic format) and `--openai-fallback`
  (OpenAI format) name upstreams to use meanwhile. Fallbacks must speak the same format as the
  request.
- **Output cap.** `--default-max-tokens` (8192) applies when the client sets no limit.
- **Repetition stop.** A rolling 32-character n-gram check over the last 6,000 characters stops
  a reply that starts repeating itself (threshold 0.85). The reply is trimmed to one copy of
  the loop and marked as stopped by length, with `quiver.stopped: repetition`. On this repo's
  own prose, code and JSON the ratio peaks at 0.53, so normal output is not cut; sentence and
  paragraph loops trip after about 1,500 characters.
- **Stats.** `GET /quiver/stats` returns counters: requests, searches, tokens in and from
  cache, retries, aborts, breaker trips, fallbacks, timeouts, upstream errors and queued
  requests.

## Proxy error delivery and fault types

Every proxy error response and every mid-stream error event keeps the provider's own error
shape valid (Anthropic `{"type": "error", "error": {"type", "message"}}`, OpenAI
`{"error": {"type", "message"}}`) and adds a `quiver` object beside it:

```json
"quiver": {"fault": "upstream_timeout", "retryable": true,
           "upstream": "https://api.example.com/v1", "attempts": 3}
```

`fault` is one of a fixed set (`quiver.faults.FAULTS`):

| fault | when | retryable |
|---|---|---|
| `request` | the request itself was bad: malformed body, or the upstream refused it with a 4xx other than 429 | no |
| `no_upstream` | a route whose wire format has no configured upstream | no |
| `route` | unknown path or method on the proxy itself | no |
| `guard` | the request guard refused it (cross-site, bad host or content type) | no |
| `upstream_timeout` | connect, first byte, idle gap or total timeout | yes |
| `upstream_rate_limit` | the upstream answered 429 (rate or concurrency limit) or sent a rate-limit error event | yes |
| `upstream_error` | the upstream answered 5xx/408, sent an error event, or the connection failed before any output | yes |
| `circuit_open` | every eligible upstream is skipped by its circuit breaker | yes |
| `stream_interrupted` | the upstream connection failed after some output was already relayed | yes |
| `quiver_internal` | an unexpected failure inside Quiver itself (details are logged, not sent) | no |

`retryable` says whether the fault is transient. `upstream` (scheme, host and path only: no
credentials or query string) is included when an upstream was involved, and `attempts` counts
upstream tries made for the request, including retries, fallbacks and output-cap probes. The
provider error `type` is mapped per format: for example `upstream_rate_limit` becomes
`rate_limit_error` in both; `upstream_timeout` becomes `timeout_error`; `circuit_open` is
`overloaded_error` for Anthropic and `service_unavailable_error` for OpenAI; an upstream's own
4xx body is passed through with its type, message and extra fields intact plus the `quiver`
object. A mid-stream error event carries the same `quiver` object (top level beside `error`).

## Known limitations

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
  loading, an upstream that does not support it costs extra upstream calls once, and a streamed
  reply to that first request arrives all at once instead of word by word.
- In pinned mode, the proxy keeps its record of each conversation in memory. After a restart,
  each conversation misses the cache once.
- `quiver expand` sends nothing until you choose where: set `QUIVER_LLM_BASE_URL` (with
  `QUIVER_LLM_MODEL`, `QUIVER_LLM_API_KEY`) to your own endpoint, or pass
  `--use-default-endpoint` for the free shared model, a third party that may log what it
  receives. It sends tool names, descriptions and parameter names, never your data, and
  prints the endpoint and model before sending.

## Research notes

Measurements, ablations and the outside benchmark are in [BENCHMARKS.md](BENCHMARKS.md). The
running changelog, with decisions and their reasons, is in [STATUS.md](../STATUS.md).
