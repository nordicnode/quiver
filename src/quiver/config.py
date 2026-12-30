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
  dense: { backend: fastembed, model: snowflake/snowflake-arctic-embed-m }  # none (default) | fastembed | auto
  result_budget_chars: 12000
  memo_ttl_s: 60         # repeat read-only calls within 60 s answered from memory (0: off)
  allow_flagged: [util__fmt@3f2a9c01]   # tools to allow despite a HIGH safety finding; pin a
                                        # definition with @<fingerprint prefix> (quiver status)
  pin_definitions: true  # hold a tool whose definition changed since first seen (quiver approve)
  policies:
    github__list_issues: { fields: [number, title, state, user.login], max_items: 30 }
```

``${VAR}`` is expanded from the environment, and an unset ``VAR`` is an error naming where
it is used. ``${VAR:-default}`` uses the default when VAR is unset or empty, ``${VAR-default}``
only when it is unset (as in a POSIX shell). Values are type-checked: a wrong type is an
error naming the key, never silently coerced (``enabled: "false"`` is not true).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from quiver.errors import QuiverError

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?:(:?-)([^}]*))?\}")


class ConfigError(QuiverError, ValueError):
    """quiver.yaml is missing, unreadable or wrong; the message names where."""


def _expand(value: Any, where: str = "") -> Any:
    if isinstance(value, str):

        def sub(m: re.Match) -> str:
            var, op, default = m.group(1), m.group(2), m.group(3) or ""
            val = os.environ.get(var)
            if op == ":-" and not val:
                return default
            if op == "-" and val is None:
                return default
            if val is None:
                raise ConfigError(f"{where or 'config'}: ${{{var}}} is not set "
                                  f"(set it, or give a default with ${{{var}:-...}})")
            return val

        return _VAR.sub(sub, value)
    if isinstance(value, list):
        return [_expand(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        return {k: _expand(v, f"{where}.{k}" if where else str(k)) for k, v in value.items()}
    return value


# ---------------------------------------------------------------- typed reads

def _str(d: dict, key: str, where: str, default: str | None = None) -> str | None:
    v = d.get(key, default)
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(v)
    raise ConfigError(f"{where}.{key} must be a string, not {type(v).__name__}")


def _bool(d: dict, key: str, where: str, default: bool) -> bool:
    v = d.get(key, default)
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "yes", "on", "1", "false", "no", "off", "0"):
        return v.strip().lower() in ("true", "yes", "on", "1")  # e.g. an expanded "${FLAG}"
    raise ConfigError(f"{where}.{key} must be true or false, not {v!r}")


def _num(d: dict, key: str, where: str, default: float, kind: type = float) -> Any:
    v = d.get(key, default)
    if isinstance(v, bool):
        raise ConfigError(f"{where}.{key} must be a number, not {v!r}")
    try:
        out = kind(v)
    except (TypeError, ValueError):
        raise ConfigError(f"{where}.{key} must be a number, not {v!r}") from None
    if kind is int and isinstance(v, float) and v != int(v):
        raise ConfigError(f"{where}.{key} must be a whole number, not {v!r}")
    return out


def _strs(d: dict, key: str, where: str) -> list[str]:
    v = d.get(key)
    if v is None:
        return []
    if not isinstance(v, list):
        raise ConfigError(f"{where}.{key} must be a list, not {type(v).__name__}")
    for i, x in enumerate(v):
        if isinstance(x, (dict, list)) or x is None:
            raise ConfigError(f"{where}.{key}[{i}] must be a string, not {x!r}")
    return [str(x) for x in v]


def _inherit(spec: dict, where: str) -> bool | list[str] | None:
    v = spec.get("inherit_env")
    if v is None:
        return None
    if isinstance(v, list):
        return _strs(spec, "inherit_env", where)
    try:
        return _bool(spec, "inherit_env", where, True)
    except ConfigError:
        raise ConfigError(f"{where}.inherit_env must be true, false or a list of variable names") from None


def _map(d: dict, key: str, where: str) -> dict[str, Any]:
    v = d.get(key)
    if v is None:
        return {}
    if not isinstance(v, dict):
        raise ConfigError(f"{where}.{key} must be a mapping, not {type(v).__name__}")
    return v


def _str_map(d: dict, key: str, where: str) -> dict[str, str]:
    out = {}
    for k, v in _map(d, key, where).items():
        if isinstance(v, (dict, list)) or v is None:
            raise ConfigError(f"{where}.{key}.{k} must be a string, not {v!r}")
        out[str(k)] = str(v)
    return out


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
    # What a stdio server inherits from Quiver's environment (see quiver.environment): None is
    # the SDK's minimal set plus proxy/CA/registry settings; False the minimal set; True
    # everything; a list adds those names to the default.
    inherit_env: bool | list[str] | None = None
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
    dense_backend: str = "none"  # none (keyword, default) | fastembed | auto (fastembed if installed)
    dense_backend_explicit: bool = False  # set by load_config when settings.dense.backend was given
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
    # At most this many tools from one server per search, unless the task names that server.
    # None: 60% of the loadout (5 of 8); 0: no cap.
    max_per_server: int | None = None
    # With this on, a server the task names by its configured name is not uncapped: its cap is
    # max(max_per_server, number of steps whose top tool is on it), the name match is
    # case-insensitive ("GitHub" names github), and its step-top tools lead the refill. Off by
    # default: measured losses at small k (evals/PREREG-named-server-cap.md).
    named_server_cap: bool = False


@dataclass
class ProxyConfig:
    """``quiver proxy`` settings. There is no default upstream: the model API is yours to name."""

    upstream: str | None = None  # Anthropic-format base URL, served at /v1/messages
    openai_upstream: str | None = None  # OpenAI-format base URL, served at /v1/chat/completions
    mode: str | None = None  # auto | native | pinned | inline
    # Trim oversized tool results in the conversation before forwarding a request upstream.
    # Off by default until answer-accuracy measurement passes (evals/PREREG-tool-trim.md).
    trim_tool_results: bool = False
    tool_result_budget_chars: int = 8000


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
    try:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    except OSError as e:
        raise ConfigError(f"cannot read config {path}: {e.strerror or e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    raw_servers = _map(raw, "servers", "config")
    raw = _expand({k: v for k, v in raw.items() if k != "servers"})
    servers = []
    for name, spec in raw_servers.items():
        name = str(name)
        where = f"servers.{name}"
        if "__" in name or name.startswith("_") or name.endswith("_"):
            raise ConfigError(f"server name {name!r}: '__' separates server and tool in tool names "
                              "(server__tool), so a server name can't contain it or start or end with '_'")
        spec = spec or {}
        if not isinstance(spec, dict):
            raise ConfigError(f"{where} must be a mapping")
        # A disabled server's variables need not be set: expand "enabled" first.
        if not _bool({"enabled": _expand(spec.get("enabled", True), f"{where}.enabled")}, "enabled", where, True):
            servers.append(ServerConfig(name=name, enabled=False))
            continue
        spec = _expand(spec, where)
        servers.append(
            ServerConfig(
                name=name,
                command=_str(spec, "command", where),
                args=_strs(spec, "args", where),
                env=_str_map(spec, "env", where),
                cwd=_str(spec, "cwd", where),
                url=_str(spec, "url", where),
                headers=_str_map(spec, "headers", where),
                enabled=_bool(spec, "enabled", where, True),
                inherit_env=_inherit(spec, where),
            )
        )
    s = _map(raw, "settings", "config")
    dense = _map(s, "dense", "settings")
    settings = Settings(
        expose=_str(s, "expose", "settings", "loadout"),
        max_tools=_num(s, "max_tools", "settings", 8, int),
        pinned=_strs(s, "pinned", "settings"),
        dense_backend=_str(dense, "backend", "settings.dense", "none"),
        dense_backend_explicit="backend" in dense,
        dense_model=_str(dense, "model", "settings.dense"),
        result_budget_chars=_num(s, "result_budget_chars", "settings", 12_000, int),
        policies=_map(s, "policies", "settings"),
        call_timeout_s=_num(s, "call_timeout_s", "settings", 120.0),
        warm_start=_num(s, "warm_start", "settings", 5, int),
        memo_ttl_s=_num(s, "memo_ttl_s", "settings", 60.0),
        allow_flagged=_strs(s, "allow_flagged", "settings"),
        pin_definitions=_bool(s, "pin_definitions", "settings", True),
        heartbeat_s=_num(s, "heartbeat_s", "settings", 30.0),
        max_per_server=None if s.get("max_per_server") is None else _num(s, "max_per_server", "settings", 0, int),
        named_server_cap=_bool(s, "named_server_cap", "settings", False),
    )
    if s.get("project"):
        settings.project = str(s["project"])
    if s.get("data_dir"):
        settings.data_dir = Path(s["data_dir"]).expanduser()
    if settings.expose not in ("loadout", "meta", "all"):
        raise ConfigError("settings.expose must be loadout, meta or all")
    px = _map(raw, "proxy", "config")
    unknown = set(px) - {"upstream", "openai_upstream", "mode", "trim_tool_results",
                        "tool_result_budget_chars"}
    if unknown:
        raise ConfigError(f"unknown proxy setting(s): {', '.join(sorted(unknown))}")
    proxy = ProxyConfig(upstream=px.get("upstream") or None, openai_upstream=px.get("openai_upstream") or None,
                        mode=px.get("mode") or None,
                        trim_tool_results=_bool(px, "trim_tool_results", "proxy", False),
                        tool_result_budget_chars=_num(px, "tool_result_budget_chars", "proxy", 8000, int))
    if proxy.tool_result_budget_chars <= 0:
        raise ConfigError("proxy.tool_result_budget_chars must be a positive whole number")
    return Config(servers=servers, settings=settings, proxy=proxy)
