"""Command line: ``quiver serve | search | status | approve | eval | init``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import anyio

from quiver import __version__
from quiver.config import Config, Settings, load_config
from quiver.errors import QuiverError

SAMPLE = """\
# Quiver configuration. Every server below sits behind the gateway; your agent sees only
# Quiver's five meta-tools plus whatever it loads for the task at hand.
servers:
  filesystem:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "${HOME}/projects"]
  # github:
  #   command: npx
  #   args: ["-y", "@modelcontextprotocol/server-github"]
  #   env: { GITHUB_PERSONAL_ACCESS_TOKEN: "${GITHUB_TOKEN}" }
  # sentry:
  #   url: https://mcp.sentry.dev/mcp
  #   headers: { Authorization: "Bearer ${SENTRY_TOKEN}" }

settings:
  expose: loadout          # loadout (recommended) | meta | all
  max_tools: 8
  dense: { backend: none }   # keyword only (default); fastembed (needs 'quiver-mcp[dense]') or auto for hybrid
  result_budget_chars: 12000
"""


def _config(args) -> Config:
    if getattr(args, "demo", False):
        from quiver.demo import demo_servers

        cfg = load_config(args.config) if args.config else Config()
        cfg.servers = demo_servers()
        return cfg
    return load_config(args.config)


def cmd_serve(args) -> None:
    from quiver.server import QuiverServer

    server = QuiverServer(_config(args))
    if args.http:
        host, _, port = args.http.rpartition(":")
        server.run("streamable-http", host=host or "127.0.0.1", port=int(port))
    else:
        server.run("stdio")


def cmd_search(args) -> None:
    from quiver.gateway import Gateway

    async def go():
        from quiver.snapshot import SnapshotPool

        cfg = _config(args)
        # The tool lists come from the on-disk snapshot a running gateway (or the last search)
        # wrote; only servers that are missing, stale or changed are started (see quiver.snapshot).
        pool = SnapshotPool(cfg, max_age_s=args.max_age, refresh=args.refresh)
        async with Gateway(cfg, pool=pool) as gw:
            if pool.connected and not args.json:
                rest = "" if len(pool.connected) == len(pool.upstreams) else "; the rest from the catalog snapshot"
                print(f"(connected to {', '.join(pool.connected)} to read their tools{rest})", file=sys.stderr)
            out = await gw.find(args.task, max_tools=args.k, load=False, explain=True, session="cli")
            if args.json:
                print(json.dumps(out, indent=1))
                return
            print(f"{len(gw.catalog)} tools indexed ({gw.retriever.mode}). Loadout for: {args.task}\n")
            for i, t in enumerate(out["tools"], 1):
                print(f"{i:2}. {t['name']:42} {'; '.join(t['why'])}")
                print(f"    {t['description'][:110]}")

    anyio.run(go)


def cmd_status(args) -> None:
    from quiver.gateway import Gateway

    async def go():
        async with Gateway(_config(args), supervise=False) as gw:
            for s in gw.pool.status():
                mark = "ok " if s["healthy"] else "ERR"
                print(f"[{mark}] {s['server']:20} {s['kind']:9} {s['tools']:4} tools  {s['error'] or ''}")
            from quiver.security import definition_fingerprint

            fps = {r.qualified: definition_fingerprint(r)[:12] for r in gw.pool.all_tools()}
            for f in gw.findings:
                where = f" [{f.where}]" if f.where else ""
                print(f"  {f.level.upper():6} {f.tool}@{fps.get(f.tool, '?')}: {f.reason}{where}")
            if gw.blocked:
                print(f"Blocked (failed the safety screen; allow with settings.allow_flagged): "
                      f"{', '.join(sorted(gw.blocked))}")
            for q, h in sorted(gw.held.items()):
                print(f"\nHeld: {q} changed since it was approved ({h['approved_fingerprint']} -> {h['fingerprint']}). "
                      f"Review, then run: quiver approve {q}")
                print("  " + json.dumps(h["changes"], indent=1, ensure_ascii=False).replace("\n", "\n  "))
            sc = gw.shortcuts()
            if sc:
                print("\nRepeated sequences (shortcut candidates):")
                for x in sc:
                    print(f"  {x['times_seen']}x  {' -> '.join(x['steps'])}")

    anyio.run(go)


def cmd_approve(args) -> None:
    from quiver.gateway import Gateway

    async def go():
        async with Gateway(_config(args), supervise=False) as gw:
            if not gw.held:
                print("Nothing is held: every tool's definition matches the one approved.")
                return
            if not args.tools and not args.all:
                print("Held tools (pass their names, or --all):")
                for q in sorted(gw.held):
                    print(f"  {q}: {', '.join(gw.held[q]['changes'])}")
                return
            done = gw.approve(None if args.all else args.tools)
            print(f"Approved {len(done)}: {', '.join(done) or 'none matched'}")

    anyio.run(go)


def cmd_eval(args) -> None:
    from quiver import evals
    from quiver.retrieval.dense import DenseIndex, resolve_embedder
    from quiver.retrieval.hybrid import HybridRetriever

    settings = load_config(args.config).settings
    data_dir = settings.data_dir
    embedder = resolve_embedder(
        settings.dense_backend,
        settings.dense_model,
        str(data_dir / "models"),
        forced="fastembed" if args.dense else None,
    )
    dense = DenseIndex(embedder, data_dir / "vectors.json") if embedder else None
    retr = HybridRetriever(dense)
    from quiver.evals_blind import BLIND

    sets = {"blind (report this one)": BLIND, "heldout (dev)": evals.HELDOUT, "tuned": evals.TASKS}
    for label, tasks in sets.items():
        print(f"\n{label}: {len(tasks)} multi-step tasks, budget k={args.k}")
        for s in evals.run(args.k, retr, tasks, True, not args.no_examples):
            print(f"  {s.name:52} complete {s.complete:4.0%}   recall {s.recall:4.0%}   tools {s.mean_tools:.1f}")


def cmd_expand(args) -> None:
    from quiver.expand import DEFAULT_BASE, NO_ENDPOINT
    from quiver.gateway import Gateway

    if not os.environ.get("QUIVER_LLM_BASE_URL") and not args.use_default_endpoint:
        raise QuiverError(NO_ENDPOINT)  # before connecting to anything

    async def go():
        async with Gateway(_config(args), supervise=False) as gw:
            recs = list(gw.catalog)
            if not os.environ.get("QUIVER_LLM_BASE_URL"):
                gw.expander.base = DEFAULT_BASE
            n = gw.expander.generate(
                recs, progress=lambda a, b: print(f"  {a}/{b} tools", flush=True), refresh=args.refresh,
                on_send=lambda k: print(f"Sending {k} tools' names, descriptions and parameter names to "
                                        f"{gw.expander.egress()}", flush=True))
            print(f"Wrote example requests for {n} new or changed tools "
                  f"({gw.expander.apply(recs)} of {len(recs)} covered).")

    anyio.run(go)


NO_UPSTREAM = ("quiver proxy needs the model API to forward to, e.g. "
               "quiver proxy --openai-upstream https://api.your-provider.com/v1 "
               "(OpenAI format) or --upstream URL (Anthropic format)")


def proxy_upstreams(args, cfg: Config) -> tuple[str | None, str | None]:
    """The proxy's upstreams: a flag, else the environment, else quiver.yaml. No default."""
    return (args.upstream or os.environ.get("QUIVER_UPSTREAM") or cfg.proxy.upstream,
            args.openai_upstream or os.environ.get("QUIVER_OPENAI_UPSTREAM") or cfg.proxy.openai_upstream)


def proxy_retriever_factory(
    dense_backend: str | None = None,
    dense_model: str | None = None,
    *,
    forced: str | None = None,
    cache_dir: str | None = None,
):
    """The proxy's retriever: hybrid (BM25 + embeddings) when the dense resolver picks
    fastembed, else BM25 only. The resolver uses the flag, settings.dense.backend or
    $QUIVER_DENSE_BACKEND; ``auto`` uses fastembed only when the ``dense`` extra is installed.
    A backend or model that cannot load warns once and falls back to keyword search, not a
    crash. Vectors are cached by content across the tool lists the proxy indexes."""
    from quiver.proxy import CachingEmbedder
    from quiver.retrieval.dense import DenseIndex, resolve_embedder
    from quiver.retrieval.hybrid import HybridRetriever

    emb = resolve_embedder(dense_backend, dense_model, cache_dir, forced=forced)
    if emb is None:
        return HybridRetriever
    cached = CachingEmbedder(emb)

    def factory():
        return HybridRetriever(DenseIndex(cached))

    return factory


def cmd_proxy(args) -> None:
    cfg = load_config(args.config)
    upstream, openai_upstream = proxy_upstreams(args, cfg)
    if not (upstream or openai_upstream):
        sys.exit(NO_UPSTREAM)
    mode = args.mode or cfg.proxy.mode or "auto"
    trim_tool_results = (args.trim_tool_results if args.trim_tool_results is not None
                         else cfg.proxy.trim_tool_results)
    tool_result_budget = (args.tool_result_budget_chars if args.tool_result_budget_chars is not None
                          else cfg.proxy.tool_result_budget_chars)
    if tool_result_budget <= 0:
        sys.exit("--tool-result-budget-chars must be a positive whole number")

    import uvicorn

    from quiver.proxy import (
        CapabilityCache,
        LoadoutProxy,
        RequestGuard,
        build_app,
        default_capability_cache,
    )

    if args.dense is None:
        backend = cfg.settings.dense_backend if cfg.settings.dense_backend_explicit else "fastembed"
        factory = proxy_retriever_factory(backend, cfg.settings.dense_model)
    elif not args.dense.strip() or args.dense.strip().lower() == "none":
        factory = proxy_retriever_factory(forced="none")
    else:
        factory = proxy_retriever_factory(dense_model=args.dense, forced="fastembed")

    from quiver.resilience import ResilienceConfig, UpstreamSpec

    fallbacks = [UpstreamSpec(u, "anthropic") for u in args.fallback] + \
        [UpstreamSpec(u, "openai") for u in args.openai_fallback]
    res = ResilienceConfig(max_concurrency=args.max_concurrency or None, default_max_tokens=args.default_max_tokens,
                           fallbacks=fallbacks)
    cache_path = default_capability_cache() if args.capability_cache is None else args.capability_cache
    from quiver.expand import Expander

    # Same example-request cache the gateway uses (written by `quiver expand`), so proxy search
    # matches gateway search; tools without cached examples are indexed as they are.
    expander = Expander(Settings().data_dir / "expansions.json")
    proxy = LoadoutProxy(upstream=upstream, openai_upstream=openai_upstream, core=args.core,
                         max_tools=args.k, retriever_factory=factory, mode=mode, enrich=expander.apply,
                         cache_breakpoints=not args.no_cache_breakpoints, resilience=res,
                         capabilities=CapabilityCache(cache_path or None),
                         trim_tool_results=trim_tool_results, tool_result_budget_chars=tool_result_budget)
    base = f"http://{args.host}:{args.port}"
    if proxy.upstream:
        how = proxy.mode
        if how == "auto":
            how = "auto: native if the upstream supports deferred loading, else pinned; checked on first use"
        print(f"/v1/messages -> {proxy.upstream}  ({how})  apps: ANTHROPIC_BASE_URL={base}")
    if proxy.openai_upstream:
        print(f"/v1/chat/completions -> {proxy.openai_upstream}  (pinned)  apps: OPENAI_BASE_URL={base}/v1")
    # The name it is bound to is a name it is reached by (IP addresses and localhost always are).
    guard = RequestGuard(allowed_origins=frozenset(args.allow_origin),
                         allowed_hosts=frozenset([*args.allow_host, args.host]))
    uvicorn.run(build_app(proxy, guard), host=args.host, port=args.port, log_level="warning")


def cmd_init(args) -> None:
    p = Path(args.path)
    if p.exists() and not args.force:
        sys.exit(f"{p} exists (use --force to overwrite)")
    p.write_text(SAMPLE)
    print(f"Wrote {p}. Add your servers, then run: quiver status")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="quiver", description="Smart MCP tool-loadout gateway")
    ap.add_argument("--version", action="version", version=f"quiver {__version__}")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--debug", action="store_true", help="show the full traceback of an error")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("-c", "--config", help="path to quiver.yaml")
        p.add_argument("--demo", action="store_true", help="use the built-in demo fleet (10 fake servers)")

    p = sub.add_parser("serve", help="run the gateway (stdio by default)")
    common(p)
    p.add_argument("--http", metavar="HOST:PORT", help="serve Streamable HTTP instead of stdio")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("search", help="show the loadout Quiver would pick for a task")
    common(p)
    p.add_argument("task")
    p.add_argument("-k", type=int, default=None, help="tools to pick (default: settings.max_tools)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--refresh", action="store_true", help="reconnect to every server instead of using the snapshot")
    p.add_argument("--max-age", type=float, default=600.0, metavar="SECONDS",
                   help="use a server's snapshotted tool list if it is younger than this (default 600)")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("status", help="check upstream servers, safety findings and shortcuts")
    common(p)
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("approve", help="approve the new definition of tools held because they changed")
    common(p)
    p.add_argument("tools", nargs="*", help="qualified tool names (quiver status lists held tools)")
    p.add_argument("--all", action="store_true", help="approve every held tool")
    p.set_defaults(fn=cmd_approve)

    p = sub.add_parser("eval", help="run the built-in multi-step benchmark")
    p.add_argument("-c", "--config", help="path to quiver.yaml (settings.dense and data_dir)")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--dense", action="store_true", help="include the dense path (needs fastembed)")
    p.add_argument("--no-examples", action="store_true", help="ignore the generated example requests")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("expand", help="have an LLM write example requests for every tool (better search)")
    common(p)
    p.add_argument("--refresh", action="store_true",
                   help="rewrite every tool's examples (tools that are new or changed are always written)")
    p.add_argument("--use-default-endpoint", action="store_true",
                   help="send tool descriptions to the free public endpoint when QUIVER_LLM_BASE_URL is unset "
                        "(a third party)")
    p.set_defaults(fn=cmd_expand)

    p = sub.add_parser("proxy", help="model proxy with built-in tool search, for any Anthropic-format or "
                                     "OpenAI-compatible model API",
                       description="Forward to your model API with Quiver's tool search built in. Give at least "
                                   "one upstream: --openai-upstream for an OpenAI-compatible API (served at "
                                   "/v1/chat/completions), --upstream for an Anthropic-format API (served at "
                                   "/v1/messages), or both.")
    p.add_argument("-c", "--config", help="path to quiver.yaml (its proxy: section)")
    p.add_argument("--upstream", help="Anthropic-format base URL, served at /v1/messages "
                                      "(or $QUIVER_UPSTREAM, or proxy.upstream in quiver.yaml)")
    p.add_argument("--openai-upstream", help="OpenAI-compatible base URL, served at /v1/chat/completions, e.g. "
                                             "https://api.your-provider.com/v1 (or $QUIVER_OPENAI_UPSTREAM, or "
                                             "proxy.openai_upstream in quiver.yaml)")
    p.add_argument("--fallback", action="append", default=[], help="fallback Anthropic-format base URL (repeatable)")
    p.add_argument("--openai-fallback", action="append", default=[], help="fallback OpenAI-format base URL")
    p.add_argument("--max-concurrency", type=int, default=0,
                   help="requests in flight per upstream; more wait in the proxy (0: no limit)")
    p.add_argument("--default-max-tokens", type=int, default=8192,
                   help="output cap applied when the client sets none (0: none)")
    p.add_argument("--no-cache-breakpoints", action="store_true", help="native mode: don't add cache_control marks")
    p.add_argument("--trim-tool-results", action=argparse.BooleanOptionalAction, default=None,
                   help="trim oversized tool results in the conversation before forwarding upstream "
                        "(default: on; --no-trim-tool-results turns it off)")
    p.add_argument("--tool-result-budget-chars", type=int, default=None, metavar="N",
                   help="character budget for each tool result in the conversation history (default: 8000)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN",
                   help="a web page origin allowed to call the proxy, e.g. https://my-tool.example (repeatable; "
                        "by default every request from a web page is refused)")
    p.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                   help="a DNS name the proxy is reached by besides localhost and IP addresses (repeatable)")
    p.add_argument("-k", type=int, default=8, help="tools loaded per search")
    p.add_argument("--core", nargs="*", default=[], help="tool names that are never deferred")
    p.add_argument("--mode", default=None, choices=["auto", "native", "pinned", "inline"],
                   help="Anthropic format only (default: auto, which checks whether the upstream supports native "
                        "and remembers it). native: defer_loading + tool_reference; pinned: fixed tool list, "
                        "found tools in the message stream, run through quiver_call (cache-safe anywhere); "
                        "inline: found tools appended to the list (breaks the prompt cache on each load)")
    p.add_argument("--capability-cache", default=None, metavar="PATH",
                   help="file that remembers which upstreams support native mode (default: "
                        "~/.cache/quiver/upstreams.json; '' to keep it in memory only)")
    p.add_argument("--dense", default=None,
                   help="embedding model or exported model directory (default: settings.dense.model, else "
                        "$QUIVER_DENSE_MODEL, else snowflake/snowflake-arctic-embed-m; hybrid when the dense "
                        "extra is installed); '' or none for BM25 only")
    p.set_defaults(fn=cmd_proxy)

    p = sub.add_parser("init", help="write a starter quiver.yaml")
    p.add_argument("path", nargs="?", default="quiver.yaml")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, stream=sys.stderr, format="%(levelname)s %(message)s"
    )
    try:
        args.fn(args)
    except BaseException as e:
        err = user_error(e)
        if err is None or args.debug:
            raise
        print(f"quiver: {err}", file=sys.stderr)
        sys.exit(2)


def user_error(e: BaseException) -> QuiverError | None:
    """The user-fixable error behind ``e`` (directly, or as the only kind inside an
    exception group raised out of a task group), else None: a bug keeps its traceback."""
    if isinstance(e, QuiverError):
        return e
    if isinstance(e, BaseExceptionGroup):
        found = [user_error(x) for x in e.exceptions]
        if found and all(found):
            return found[0]
    return None


if __name__ == "__main__":
    main()
