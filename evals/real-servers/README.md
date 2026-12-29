# Real-server check

Quiver against 8 real, no-auth MCP servers (56 tools): the official filesystem, memory,
sequential-thinking, git, fetch, time and sqlite servers, plus remote DeepWiki over HTTP.
Written by an outside tester on 2026-12-29.

```
QUIVER_TEST_DIR=/path/to/scratch python evals/real-servers/suite.py evals/real-servers/quiver.yaml [--e2e]
```

Setup notes are at the top of `quiver.yaml`. A task counts as complete when every needed tool
group has a tool in the 8-tool loadout.

| Commit | Keyword | Hybrid |
|---|---|---|
| 5b8873b (2026-12-29) | 7/12 | 9/12 |

These 12 tasks have been read while fixing Quiver, so they are a regression check, not a
blind test. Don't tune on them; use them to catch real-world breakage.
