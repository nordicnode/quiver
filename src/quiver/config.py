"""Configuration: ``quiver.yaml``.

```yaml
servers:
  github:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-github"]
    env: { GITHUB_PERSONAL_ACCESS_TOKEN: "${GITHUB_TOKEN}" }
  sentry:
    url: https://mcp.sentry.dev/mcp
    headers: { Authorization: "Bearer ${SENTRY_TOKEN}" }

settings:
  expose: loadout        # loadout | meta | all
  max_tools: 8
  pinned: [github__get_me]
  dense: { backend: fastembed, model: snowflake/snowflake-arctic-embed-m }   # or backend: none
  result_budget_chars: 12000
  memo_ttl_s: 60         # repeat read-only calls within 60 s answered from memory (0: off)
  allow_flagged: [util__fmt@3f2a9c01]   # tools to allow despite a HIGH safety finding; pin a
                                        # definition with @<fingerprint prefix> (quiver status)
  pin_definitions: true  # hold a tool whose definition changed since first seen (quiver approve)
  policies:
    github__list_issues: { fields: [number, title, state, user.login], max_items: 30 }
```

``${VAR}`` and ``${VAR:-default}`` are expanded from the environment.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


@dataclass
class ServerConfig:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    # In-process server object (tests and embedding only).
    instance: Any = None

    @property
    def kind(self) -> str:
        if self.instance is not None:
            return "inprocess"
        if self.url:
            return "http"
        if self.command:
            return "stdio"
        raise ValueError(f"server {self.name!r} needs a command or a url")


@dataclass
class Settings:
    expose: str = "loadout"
    max_tools: int = 8
    pinned: list[str] = field(default_factory=list)
    dense_backend: str = "none"
    dense_model: str | None = None
    result_budget_chars: int = 12_000
    policies: dict[str, dict[str, Any]] = field(default_factory=dict)
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("QUIVER_HOME", "~/.quiver")).expanduser())
    call_timeout_s: float = 120.0
    # Which project's habits to learn and use. Default: $QUIVER_PROJECT, else the folder name.
    project: str = field(default_factory=lambda: os.environ.get("QUIVER_PROJECT") or Path.cwd().name)
    warm_start: int = 5  # preload this many of the project's favourite tools at startup
    # Identical read-only calls within this many seconds in one session are answered from
    # memory instead of the upstream (0 turns it off). Any other call clears the memory.
    memo_ttl_s: float = 60.0
    # Tools allowed despite a HIGH safety finding: "server__tool", or "server__tool@<hex>" to
    # allow only the definition with that fingerprint (a changed definition is blocked again).
    allow_flagged: list[str] = field(default_factory=list)
    # Trust on first use: record each tool's definition the first time it is seen and hold the
    # tool out of every loadout if it later changes, until ``quiver approve``.
    pin_definitions: bool = True
    # Each upstream is pinged this often; a failed or slow ping marks it down and Quiver
    # reconnects with backoff (1 s doubling to 60 s).
    heartbeat_s: float = 30.0


@dataclass
class ProxyConfig:
    """``quiver proxy`` settings. There is no default upstream: the model API is yours to name."""

    upstream: str | None = None  # Anthropic-format base URL, served at /v1/messages
    openai_upstream: str | None = None  # OpenAI-format base URL, served at /v1/chat/completions
    mode: str | None = None  # auto | native | pinned | inline


@dataclass
class Config:
    servers: list[ServerConfig] = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)
    proxy: ProxyConfig = field(default_factory=ProxyConfig)


def load_config(path: str | Path | None) -> Config:
    if path is None:
        for cand in ("quiver.yaml", "quiver.yml", Path("~/.quiver/quiver.yaml").expanduser()):
            if Path(cand).exists():
                path = cand
                break
    if path is None:
        return Config()
    raw = _expand(yaml.safe_load(Path(path).read_text()) or {})
    servers = []
    for name, spec in (raw.get("servers") or {}).items():
        name = str(name)
        if "__" in name or name.startswith("_") or name.endswith("_"):
            raise ValueError(f"server name {name!r}: '__' separates server and tool in tool names "
                             "(server__tool), so a server name can't contain it or start or end with '_'")
        spec = spec or {}
        servers.append(
            ServerConfig(
                name=name,
                command=spec.get("command"),
                args=[str(a) for a in spec.get("args", [])],
                env={k: str(v) for k, v in (spec.get("env") or {}).items()},
                cwd=spec.get("cwd"),
                url=spec.get("url"),
                headers={k: str(v) for k, v in (spec.get("headers") or {}).items()},
                enabled=spec.get("enabled", True),
            )
        )
    s = raw.get("settings") or {}
    dense = s.get("dense") or {}
    settings = Settings(
        expose=s.get("expose", "loadout"),
        max_tools=int(s.get("max_tools", 8)),
        pinned=list(s.get("pinned", [])),
        dense_backend=dense.get("backend", "none"),
        dense_model=dense.get("model"),
        result_budget_chars=int(s.get("result_budget_chars", 12_000)),
        policies=s.get("policies") or {},
        call_timeout_s=float(s.get("call_timeout_s", 120)),
        warm_start=int(s.get("warm_start", 5)),
        memo_ttl_s=float(s.get("memo_ttl_s", 60)),
        allow_flagged=[str(x) for x in (s.get("allow_flagged") or [])],
        pin_definitions=bool(s.get("pin_definitions", True)),
        heartbeat_s=float(s.get("heartbeat_s", 30)),
    )
    if s.get("project"):
        settings.project = str(s["project"])
    if s.get("data_dir"):
        settings.data_dir = Path(s["data_dir"]).expanduser()
    if settings.expose not in ("loadout", "meta", "all"):
        raise ValueError("settings.expose must be loadout, meta or all")
    px = raw.get("proxy") or {}
    unknown = set(px) - {"upstream", "openai_upstream", "mode"}
    if unknown:
        raise ValueError(f"unknown proxy setting(s): {', '.join(sorted(unknown))}")
    proxy = ProxyConfig(upstream=px.get("upstream") or None, openai_upstream=px.get("openai_upstream") or None,
                        mode=px.get("mode") or None)
    return Config(servers=servers, settings=settings, proxy=proxy)
