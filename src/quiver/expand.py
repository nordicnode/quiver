"""Document expansion: have an LLM write the requests a person would make for each tool.

Tool descriptions are written by developers ("Delete a calendar event"); people ask in their
own words ("cancel tomorrow's standup"). Adding a handful of example requests to each tool's
search text closes that gap, and published results (e.g. "Tools are under-documented",
ICLR 2026) show it reliably improves tool retrieval.

The model sees only the tool's server, name, description and parameters, never your tasks,
so this cannot leak a benchmark's answers. Results are cached by tool fingerprint and only
regenerated when a tool changes. Any OpenAI-compatible endpoint works. Nothing is sent
until an endpoint is chosen: $QUIVER_LLM_BASE_URL (and $QUIVER_LLM_MODEL), or explicitly
the free, keyless public default (``quiver expand --use-default-endpoint``), which is a
third party: tool names, descriptions and parameter names leave the machine.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.request
from pathlib import Path

from quiver.catalog import ToolRecord

log = logging.getLogger(__name__)

DEFAULT_BASE = "https://ai-gateway.kilo.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"

NO_ENDPOINT = ("quiver expand sends tool names, descriptions and parameter names to an LLM. Choose where: "
               "set QUIVER_LLM_BASE_URL (and QUIVER_LLM_MODEL, QUIVER_LLM_API_KEY) to an OpenAI-compatible "
               f"endpoint, or pass --use-default-endpoint to use the free public one ({DEFAULT_BASE})")

PROMPT = """You help a search engine find software tools from what people type.
For EACH tool below, write {n} different requests a real user might type to an AI assistant when they need that tool.
Rules:
- Everyday language, the way people actually talk ("cancel tomorrow's standup", "is the web container down?").
- Vary the wording a lot: synonyms, slang, goals instead of actions, short and long, with and without the app's name.
- Each request must only make sense for THIS tool, not its neighbours.
- Never use the tool's own name.
- Make at least a third of them bigger tasks where this tool is only ONE step, worded by
  the goal rather than the action ("open the pricing page and tell me what Pro costs" for a
  tool that reads the page; "move my 3pm to Friday" for a tool that lists events first).
Reply with JSON only: {{"<tool name>": ["request", ...], ...}}

Tools:
{tools}"""


def _tool_blurb(r: ToolRecord) -> str:
    params = ", ".join(r.param_names) or "none"
    return f'- "{r.qualified}" (app: {r.server}): {r.description} Parameters: {params}.'


class Expander:
    def __init__(
        self,
        cache_path: Path,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        per_tool: int = 10,
        batch: int = 6,
    ) -> None:
        self.cache_path = cache_path
        # No silent default: egress to a third party must be chosen (base_url=DEFAULT_BASE).
        self.base = base_url or os.environ.get("QUIVER_LLM_BASE_URL") or None
        self.model = model or os.environ.get("QUIVER_LLM_MODEL", DEFAULT_MODEL)
        self.key = api_key if api_key is not None else os.environ.get("QUIVER_LLM_API_KEY", "")
        self.per_tool = per_tool
        self.batch = batch
        from quiver.statefile import read_json

        cache = read_json(cache_path, {})
        self.cache: dict[str, list[str]] = cache if isinstance(cache, dict) else {}
        self._sets: dict[str, list[str]] = {}
        self._deletes: set[str] = set()

    def _save(self) -> None:
        """Merge this run's new and dropped examples into the file under its lock, so two
        runs (or a run and another process) never drop each other's entries."""
        from quiver.statefile import merge_keys, update_json

        sets, deletes = dict(self._sets), set(self._deletes)
        self.cache = update_json(self.cache_path, lambda disk: merge_keys(disk, sets, deletes), {}, indent=1)
        self._sets.clear()
        self._deletes.clear()

    def egress(self) -> str:
        """Where tool descriptions go, for the notice printed before anything is sent."""
        return f"{self.base}/chat/completions (model {self.model})"

    def _chat(self, prompt: str) -> str:
        if not self.base:
            from quiver.errors import QuiverError

            raise QuiverError(NO_ENDPOINT)
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.7}
        headers = {"content-type": "application/json", "user-agent": "quiver/0.3"}
        if self.key:
            headers["authorization"] = f"Bearer {self.key}"
        for attempt in range(5):
            req = urllib.request.Request(
                f"{self.base}/chat/completions", data=json.dumps(body).encode(), headers=headers
            )
            try:
                with urllib.request.urlopen(req, timeout=240) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"] or ""
            except Exception as e:
                wait = 15 * (attempt + 1)
                log.warning("expansion request failed (%s); retrying in %ss", e, wait)
                time.sleep(wait)
        raise RuntimeError("expansion endpoint kept failing")

    @staticmethod
    def _parse(text: str) -> dict[str, list[str]]:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return {}
        try:
            data = json.loads(m.group(0))
        except ValueError:
            return {}
        return {k: [str(x) for x in v if isinstance(x, str)] for k, v in data.items() if isinstance(v, list)}

    def key_for(self, r: ToolRecord) -> str:
        # Keyed on what the tool *does* (its name and description), not its full schema: a
        # reworded parameter doc should not throw away examples that are still right.
        import hashlib

        h = hashlib.sha256(f"{r.server}\0{r.name}\0{r.description or ''}".encode()).hexdigest()[:16]
        return f"{r.qualified}:{h}"

    def _lookup(self, r: ToolRecord) -> list[str] | None:
        ex = self.cache.get(self.key_for(r))
        if ex:
            return ex
        # Same tool, older key (cache written by an earlier version, or the description was
        # touched up): still far better than nothing until `quiver expand` refreshes it.
        prefix = f"{r.qualified}:"
        for k, v in self.cache.items():
            if k.startswith(prefix) and v:
                return v
        return None

    def apply(self, records: list[ToolRecord]) -> int:
        """Attach cached expansions; returns how many tools have them."""
        n = 0
        for r in records:
            ex = self._lookup(r)
            if ex:
                r.expansions = ex[: self.per_tool]
                n += 1
        return n

    def generate(self, records: list[ToolRecord], progress=None, refresh: bool = False, on_send=None) -> int:
        """Write examples for every tool without examples for its *current* description: new
        tools and tools whose description changed (their old examples, still used for search
        until now, are replaced). ``refresh``: regenerate every tool's examples."""
        todo = [r for r in records if refresh or self.key_for(r) not in self.cache]
        if todo and on_send:
            on_send(len(todo))
        done = 0
        for i in range(0, len(todo), self.batch):
            chunk = todo[i : i + self.batch]
            prompt = PROMPT.format(n=self.per_tool, tools="\n".join(_tool_blurb(r) for r in chunk))
            parsed = self._parse(self._chat(prompt))
            for r in chunk:
                ex = parsed.get(r.qualified) or parsed.get(r.name)
                if ex:
                    key = self.key_for(r)
                    for stale in [k for k in self.cache if k.startswith(f"{r.qualified}:") and k != key]:
                        del self.cache[stale]  # examples written for an older description
                        self._deletes.add(stale)
                        self._sets.pop(stale, None)
                    self.cache[key] = ex[: self.per_tool]
                    self._sets[key] = self.cache[key]
                    self._deletes.discard(key)
                    done += 1
            self._save()
            if progress:
                progress(min(i + self.batch, len(todo)), len(todo))
        return done
