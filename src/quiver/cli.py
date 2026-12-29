"""Command line: ``quiver serve | search | status | eval | init``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import anyio

from quiver import __version__
from quiver.config import Config, load_config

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
  dense: { backend: fastembed }   # needs: pip install 'quiver-mcp[dense]'; or backend: none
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
        async with Gateway(_config(args)) as gw:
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
        async with Gateway(_config(args)) as gw:
            for s in gw.pool.status():
                mark = "ok " if s["healthy"] else "ERR"
                print(f"[{mark}] {s['server']:20} {s['kind']:9} {s['tools']:4} tools  {s['error'] or ''}")
            for f in gw.findings:
                print(f"  {f.level.upper():6} {f.tool}: {f.reason}")
            if gw.blocked:
                print(f"Blocked (failed the safety screen): {', '.join(sorted(gw.blocked))}")
            sc = gw.shortcuts()
            if sc:
                print("\nRepeated sequences (shortcut candidates):")
                for x in sc:
                    print(f"  {x['times_seen']}x  {' -> '.join(x['steps'])}")

    anyio.run(go)


def cmd_eval(args) -> None:
    from quiver import evals
    from quiver.retrieval.hybrid import HybridRetriever

    retr = None
    if args.dense:
        from quiver.retrieval.dense import DenseIndex, FastEmbedder

        retr = HybridRetriever(DenseIndex(FastEmbedder()))
    from quiver.evals_blind import BLIND

    sets = {"blind (report this one)": BLIND, "heldout (dev)": evals.HELDOUT, "tuned": evals.TASKS}
    for label, tasks in sets.items():
        print(f"\n{label}: {len(tasks)} multi-step tasks, budget k={args.k}")
        for s in evals.run(args.k, retr, tasks, True, not args.no_examples):
            print(f"  {s.name:52} complete {s.complete:4.0%}   recall {s.recall:4.0%}   tools {s.mean_tools:.1f}")


def cmd_expand(args) -> None:
    from quiver.gateway import Gateway

    async def go():
        async with Gateway(_config(args)) as gw:
            recs = list(gw.catalog)
            n = gw.expander.generate(recs, progress=lambda a, b: print(f"  {a}/{b} tools", flush=True))
            print(f"Wrote example requests for {n} new tools ({gw.expander.apply(recs)} of {len(recs)} covered).")

    anyio.run(go)


def cmd_proxy(args) -> None:
    import uvicorn

    from quiver.proxy import LoadoutProxy, build_app
    from quiver.retrieval.hybrid import HybridRetriever

    factory = HybridRetriever
    if args.dense:
        from quiver.retrieval.dense import DenseIndex, FastEmbedder

        emb = FastEmbedder(args.dense)

        def factory():
            return HybridRetriever(DenseIndex(emb))

    from quiver.resilience import ResilienceConfig, UpstreamSpec

    fallbacks = [UpstreamSpec(u, "anthropic") for u in args.fallback] + \
        [UpstreamSpec(u, "openai") for u in args.openai_fallback]
    res = ResilienceConfig(max_concurrency=args.max_concurrency or None, default_max_tokens=args.default_max_tokens,
                           fallbacks=fallbacks)
    proxy = LoadoutProxy(upstream=args.upstream, openai_upstream=args.openai_upstream, core=args.core,
                         max_tools=args.k, retriever_factory=factory, mode=args.mode,
                         cache_breakpoints=not args.no_cache_breakpoints, resilience=res)
    print(f"mode: {proxy.mode} (/v1/messages), {proxy.mode_for('openai')} (/v1/chat/completions)")
    print(f"Quiver proxy -> {proxy.upstream} | {proxy.openai_upstream}  "
          f"(set ANTHROPIC_BASE_URL=http://{args.host}:{args.port} or OPENAI_BASE_URL=http://{args.host}:{args.port}/v1)")
    uvicorn.run(build_app(proxy), host=args.host, port=args.port, log_level="warning")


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
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("status", help="check upstream servers, safety findings and shortcuts")
    common(p)
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("eval", help="run the built-in multi-step benchmark")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--dense", action="store_true", help="include the dense path (needs fastembed)")
    p.add_argument("--no-examples", action="store_true", help="ignore the generated example requests")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("expand", help="have an LLM write example requests for every tool (better search)")
    common(p)
    p.set_defaults(fn=cmd_expand)

    p = sub.add_parser("proxy", help="model proxy with built-in tool search, Anthropic and OpenAI formats "
                                     "(DeepSeek by default)")
    p.add_argument("--upstream", help="upstream Anthropic-format base URL (default: DeepSeek)")
    p.add_argument("--openai-upstream", help="upstream OpenAI-format base URL for /v1/chat/completions "
                                             "(default: DeepSeek)")
    p.add_argument("--fallback", action="append", default=[], help="fallback Anthropic-format base URL (repeatable)")
    p.add_argument("--openai-fallback", action="append", default=[], help="fallback OpenAI-format base URL")
    p.add_argument("--max-concurrency", type=int, default=0,
                   help="requests in flight per upstream; more wait in the proxy (0: no limit)")
    p.add_argument("--default-max-tokens", type=int, default=8192,
                   help="output cap applied when the client sets none (0: none)")
    p.add_argument("--no-cache-breakpoints", action="store_true", help="native mode: don't add cache_control marks")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("-k", type=int, default=8, help="tools loaded per search")
    p.add_argument("--core", nargs="*", default=[], help="tool names that are never deferred")
    p.add_argument("--mode", default="auto", choices=["auto", "native", "pinned", "inline"],
                   help="native: defer_loading + tool_reference (DeepSeek, Anthropic); pinned: fixed tool list, "
                        "found tools in the message stream, run through quiver_call (cache-safe anywhere); "
                        "inline: found tools appended to the list (breaks the prompt cache on each load)")
    p.add_argument("--dense", default=os.environ.get("QUIVER_DENSE_MODEL") or "snowflake/snowflake-arctic-embed-m",
                   help="embedding model or exported model directory (default: $QUIVER_DENSE_MODEL, else "
                        "snowflake/snowflake-arctic-embed-m); '' for BM25 only")
    p.set_defaults(fn=cmd_proxy)

    p = sub.add_parser("init", help="write a starter quiver.yaml")
    p.add_argument("path", nargs="?", default="quiver.yaml")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, stream=sys.stderr, format="%(levelname)s %(message)s"
    )
    args.fn(args)


if __name__ == "__main__":
    main()
