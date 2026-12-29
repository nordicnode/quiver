"""Usage memory: what you actually call, together, in what order, for which requests.

Everything stays in one local SQLite file. Nothing leaves the machine. The planner uses it
three ways:

* **companions**: tools you tend to call in the same session as tools already chosen;
* **next steps**: tools you tend to call right after a given tool;
* **learned queries**: requests that previously led to a tool being called, so a similar
  request finds that tool even if its description never mentions your words.

It also mines repeated call sequences, which become shortcut (macro) suggestions.
"""

from __future__ import annotations

import itertools
import json
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path

from quiver.text import tokenize

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
  id INTEGER PRIMARY KEY, ts REAL NOT NULL, session TEXT NOT NULL, tool TEXT NOT NULL,
  ok INTEGER NOT NULL, result_bytes INTEGER NOT NULL DEFAULT 0, ms INTEGER NOT NULL DEFAULT 0,
  project TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS calls_session ON calls(session, id);
CREATE TABLE IF NOT EXISTS queries (
  id INTEGER PRIMARY KEY, ts REAL NOT NULL, session TEXT NOT NULL, query TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS queries_session ON queries(session, id);
CREATE TABLE IF NOT EXISTS flows (
  producer TEXT NOT NULL, consumer TEXT NOT NULL, param TEXT NOT NULL, n INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (producer, consumer, param)
);
CREATE TABLE IF NOT EXISTS arg_shapes (
  tool TEXT NOT NULL, param TEXT NOT NULL, shape TEXT NOT NULL, n INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (tool, param, shape)
);
CREATE TABLE IF NOT EXISTS learned (
  tool TEXT NOT NULL, query TEXT NOT NULL, n INTEGER NOT NULL DEFAULT 1, PRIMARY KEY (tool, query)
);
"""


class UsageStore:
    """``project`` scopes the memory: each project (a repo, a game, a store) learns its own habits.
    Reads prefer the current project's history and fall back to everything when it is thin."""

    def __init__(self, path: Path | str = ":memory:", project: str = "") -> None:
        self.project = project
        if path != ":memory:":
            from quiver.statefile import private_file

            private_file(path)  # 0600 in a 0700 dir; SQLite gives its journal the same mode
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(SCHEMA)
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(calls)")}
        if "project" not in cols:  # upgrade a v0.1 database
            self._db.execute("ALTER TABLE calls ADD COLUMN project TEXT NOT NULL DEFAULT ''")
        self._lock = threading.Lock()
        # Values each session's tools returned recently: value -> tool that returned it.
        self._seen: dict[str, dict[str, str]] = {}
        self.flow_version = 0  # bumps whenever a new data flow is learned
        self.shape_version = 0  # bumps whenever a new argument shape is seen

    # ---------- writes ----------
    def record_query(self, session: str, query: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO queries(ts, session, query) VALUES (?,?,?)", (time.time(), session, query)
            )
            self._db.commit()

    def record_call(self, session: str, tool: str, ok: bool, result_bytes: int = 0, ms: int = 0,
                    arguments: dict | None = None, result: object = None) -> None:
        """Log a call. With ``arguments`` and ``result``, also learn real data flow: when an
        argument value is one a previous tool in this session returned, that tool is where
        this parameter comes from (``slack_search_messages`` -> ``thread_ts``)."""
        with self._lock:
            if ok:
                self._record_shapes(tool, arguments or {})
            seen = self._seen.setdefault(session, {})
            for param, value in (arguments or {}).items():
                key = _flow_key(value)
                producer = seen.get(key) if key else None
                if producer and producer != tool:
                    self._db.execute(
                        "INSERT INTO flows(producer, consumer, param, n) VALUES (?,?,?,1) "
                        "ON CONFLICT(producer, consumer, param) DO UPDATE SET n=n+1",
                        (producer, tool, param),
                    )
                    self.flow_version += 1
            if ok and result is not None:
                for v in _scalars(result):
                    key = _flow_key(v)
                    if key:
                        seen[key] = tool
                if len(seen) > 5000:  # keep the newest values
                    for k in list(seen)[: len(seen) - 5000]:
                        del seen[k]
            if len(self._seen) > 200:
                self._seen.pop(next(iter(self._seen)))
            self._db.execute(
                "INSERT INTO calls(ts, session, tool, ok, result_bytes, ms, project) VALUES (?,?,?,?,?,?,?)",
                (time.time(), session, tool, int(ok), result_bytes, ms, self.project),
            )
            if ok:
                # Credit the most recent request in this session (within 30 minutes) with this tool.
                row = self._db.execute(
                    "SELECT query FROM queries WHERE session=? AND ts>? ORDER BY id DESC LIMIT 1",
                    (session, time.time() - 1800),
                ).fetchone()
                if row:
                    self._db.execute(
                        "INSERT INTO learned(tool, query, n) VALUES (?,?,1) "
                        "ON CONFLICT(tool, query) DO UPDATE SET n=n+1",
                        (tool, row[0]),
                    )
            self._db.commit()

    def _record_shapes(self, tool: str, arguments: dict) -> None:
        """The *shape* of each scalar argument a successful call took (``facebook/react`` ->
        ``a/a``), never the value itself: what the parameter accepts, for literal grounding."""
        from quiver.grounding import shape

        for param, value in arguments.items():
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                continue
            v = str(value).strip()
            if not v or len(v) > 200 or "\n" in v:
                continue
            sh = shape(v)
            if len(sh) > 60:
                continue
            cur = self._db.execute(
                "INSERT INTO arg_shapes(tool, param, shape, n) VALUES (?,?,?,1) "
                "ON CONFLICT(tool, param, shape) DO UPDATE SET n=n+1 RETURNING n", (tool, param, sh))
            if cur.fetchone()[0] == 1:
                self.shape_version += 1

    def arg_shapes(self) -> dict[tuple[str, str], list[str]]:
        """(tool, param) -> shapes of the values it was really called with (one per call)."""
        out: dict[tuple[str, str], list[str]] = {}
        for tool, param, sh, n in self._db.execute("SELECT tool, param, shape, n FROM arg_shapes"):
            out.setdefault((tool, param), []).extend([sh] * min(int(n), 20))
        return out

    # ---------- reads ----------
    def flow_producers(self, consumer: str, param: str) -> list[tuple[str, int]]:
        """Tools whose output has actually been passed into ``consumer``'s ``param``."""
        rows = self._db.execute(
            "SELECT producer, n FROM flows WHERE consumer=? AND param=? ORDER BY n DESC, producer",
            (consumer, param),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def _sessions(self, limit: int = 500) -> list[list[str]]:
        rows: list = []
        if self.project:
            rows = self._db.execute(
                "SELECT session, tool FROM calls WHERE ok=1 AND project=? AND session IN "
                "(SELECT session FROM calls WHERE project=? GROUP BY session ORDER BY MAX(id) DESC LIMIT ?) ORDER BY id",
                (self.project, self.project, limit),
            ).fetchall()
        if len({r[0] for r in rows}) < 3:  # thin project history: use everything
            rows = self._db.execute(
                "SELECT session, tool FROM calls WHERE ok=1 AND session IN "
                "(SELECT session FROM calls GROUP BY session ORDER BY MAX(id) DESC LIMIT ?) ORDER BY id",
                (limit,),
            ).fetchall()
        seqs: dict[str, list[str]] = {}
        for s, t in rows:
            seqs.setdefault(s, []).append(t)
        return list(seqs.values())

    def call_count(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]

    def companions(self, tools: list[str], limit: int = 5) -> list[tuple[str, float]]:
        """Tools that co-occur in sessions with ``tools`` (lift-style score in 0..1)."""
        chosen = set(tools)
        if not chosen:
            return []
        co: Counter = Counter()
        base = 0
        for seq in self._sessions():
            s = set(seq)
            if s & chosen:
                base += 1
                for t in s - chosen:
                    co[t] += 1
        if not base:
            return []
        return [(t, n / base) for t, n in co.most_common(limit) if n >= 2]

    def next_steps(self, tool: str, limit: int = 3) -> list[tuple[str, float]]:
        nxt: Counter = Counter()
        total = 0
        for seq in self._sessions():
            for a, b in itertools.pairwise(seq):
                if a == tool and b != tool:
                    nxt[b] += 1
                    total += 1
        return [(t, n / total) for t, n in nxt.most_common(limit) if n >= 2] if total else []

    def learned(self, query: str, limit: int = 5) -> list[tuple[str, float]]:
        """Tools previously called after requests similar to ``query`` (token Jaccard x log count)."""
        q = set(tokenize(query))
        if not q:
            return []
        scores: dict[str, float] = {}
        for tool, past, n in self._db.execute("SELECT tool, query, n FROM learned"):
            p = set(tokenize(past))
            if not p:
                continue
            j = len(q & p) / len(q | p)
            if j >= 0.34:
                scores[tool] = max(scores.get(tool, 0.0), j * min(1.0, 0.5 + 0.25 * n))
        return sorted(scores.items(), key=lambda x: -x[1])[:limit]

    def logged_requests(self, limit: int = 2000) -> list[tuple[str, frozenset[str]]]:
        """Past requests with the set of tools each one led to, oldest first (the usage lane's
        documents). The newest ``limit`` distinct requests."""
        groups: dict[str, set[str]] = {}
        for tool, query in self._db.execute("SELECT tool, query FROM learned ORDER BY rowid"):
            groups.setdefault(query, set()).add(tool)
        items = [(q, frozenset(ts)) for q, ts in groups.items()]
        return items[-limit:]

    def log_size(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM learned").fetchone()[0]

    def seed_requests(self, pairs) -> int:
        """Add (request, tools it led to) pairs, e.g. from a public log, as if they had been
        used here. Returns how many request-tool pairs were added."""
        n = 0
        with self._lock:
            for query, tools in pairs:
                for tool in sorted(set(tools)):
                    if query and tool:
                        self._db.execute(
                            "INSERT INTO learned(tool, query, n) VALUES (?,?,1) "
                            "ON CONFLICT(tool, query) DO UPDATE SET n=n+1",
                            (tool, query),
                        )
                        n += 1
            self._db.commit()
        return n

    def import_jsonl(self, path: Path | str) -> int:
        """Seed from a JSON-lines log: one ``{"query": "...", "tools": ["server__tool", ...]}``
        per line."""
        pairs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    pairs.append((str(row["query"]), [str(t) for t in row.get("tools") or []]))
        return self.seed_requests(pairs)

    def frequent_sequences(self, min_count: int = 3, max_len: int = 4) -> list[tuple[tuple[str, ...], int]]:
        """Repeated runs of 2..max_len consecutive distinct calls, longest and commonest first."""
        grams: Counter = Counter()
        for seq in self._sessions():
            for n in range(2, max_len + 1):
                for i in range(len(seq) - n + 1):
                    g = tuple(seq[i : i + n])
                    if len(set(g)) == n:
                        grams[g] += 1
        found = [(g, c) for g, c in grams.items() if c >= min_count]
        # Drop a gram when a longer gram containing it is just as common.
        keep = []
        for g, c in found:
            if not any(len(h) > len(g) and c2 >= c and _contains(h, g) for h, c2 in found):
                keep.append((g, c))
        keep.sort(key=lambda x: (-len(x[0]) * x[1], x[0]))
        return keep

    def call_counts(self, limit: int = 200) -> dict[str, int]:
        """Successful calls per tool, this project first (all projects when it has none)."""
        rows = self._db.execute(
            "SELECT tool, COUNT(*) FROM calls WHERE ok=1 AND project=? GROUP BY tool ORDER BY 2 DESC LIMIT ?",
            (self.project, limit),
        ).fetchall() or self._db.execute(
            "SELECT tool, COUNT(*) FROM calls WHERE ok=1 GROUP BY tool ORDER BY 2 DESC LIMIT ?", (limit,)
        ).fetchall()
        return {t: n for t, n in rows}

    def favourites(self, limit: int = 5, min_calls: int = 3) -> list[str]:
        """This project's most-used tools (for warm-starting a session's loadout)."""
        rows = self._db.execute(
            "SELECT tool, COUNT(*) n FROM calls WHERE ok=1 AND project=? GROUP BY tool HAVING n>=? "
            "ORDER BY n DESC LIMIT ?",
            (self.project, min_calls, limit),
        ).fetchall()
        return [t for t, _ in rows]

    def stats(self) -> dict:
        rows = self._db.execute(
            "SELECT tool, COUNT(*), SUM(ok), AVG(ms), SUM(result_bytes) FROM calls GROUP BY tool "
            "ORDER BY COUNT(*) DESC LIMIT 50"
        ).fetchall()
        return {
            "calls": self.call_count(),
            "tools": [
                {"tool": t, "calls": n, "ok": ok, "avg_ms": round(ms or 0), "result_bytes": b}
                for t, n, ok, ms, b in rows
            ],
        }


def _contains(h: tuple, g: tuple) -> bool:
    n = len(g)
    return any(h[i : i + n] == g for i in range(len(h) - n + 1))


def _scalars(obj: object, depth: int = 0):
    """Every string and number inside a tool result (MCP content blocks, JSON text, or
    structured content)."""
    if depth > 8:
        return
    if isinstance(obj, dict):
        if obj.get("type") == "text" and isinstance(obj.get("text"), str):
            text = obj["text"]
            try:
                yield from _scalars(json.loads(text), depth + 1)
            except ValueError:
                yield text
            return
        for v in obj.values():
            yield from _scalars(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj[:500]:
            yield from _scalars(v, depth + 1)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (str, int, float)):
        yield obj


def _flow_key(value: object) -> str | None:
    """Values distinctive enough to trace: IDs, keys, timestamps, names. Short words and
    small numbers ("ok", 1, 2) would link unrelated calls."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return str(value) if abs(value) >= 100 else None
    if isinstance(value, str):
        v = value.strip()
        if 3 <= len(v) <= 200 and "\n" not in v:
            return v
    return None
