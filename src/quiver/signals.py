"""Structural signals that pure text retrieval misses. Quiver's own inventions:

* **App affinity**: when a request names an app ("in Slack", "the Jira ticket", "our docker
  container"), tools of that server rank higher. Each server's vocabulary is learned
  automatically from the catalog: words that appear almost only in that server's tools.

* **Argument affordance**: concrete things in the request (a URL, an email, a #channel, a
  Jira key, "PR 87", a file path, a time) are matched to the parameters that take them, so
  "open example.com" favours the tool with a ``url`` parameter.

* **Prerequisite closure**: a write tool usually needs an ID it cannot invent. When a chosen
  tool requires an ID-like parameter (``event_id``, ``thread_ts``, ``channel_id``, ``ref``)
  that the request does not supply, the read tool on the same server that produces that ID
  joins the loadout ("move my meeting" needs ``list_events`` before ``update_event``).
"""

from __future__ import annotations

import re
from collections import Counter, OrderedDict, defaultdict

from quiver.catalog import Catalog, ToolRecord
from quiver.text import split_identifier, tokenize

# ---------------------------------------------------------------- app affinity

GENERIC = set(tokenize(
    "list get create update delete add remove search find read write file new existing set details run "
    "message issue name type status result data item items info specific multiple single current page"
))


class AppVocabulary:
    def __init__(self, catalog: Catalog, purity: float = 0.75, min_tools: int = 2, literal_mode: str = "learned") -> None:
        self.literal_mode = literal_mode
        by_server: dict[str, Counter] = defaultdict(Counter)
        for rec in catalog:
            toks = set(tokenize(f"{rec.server} {rec.name} {rec.description}"))
            by_server[rec.server].update(toks)
        total: Counter = Counter()
        for c in by_server.values():
            total.update(c)
        self.vocab: dict[str, set[str]] = {}
        for server, c in by_server.items():
            words = set(tokenize(server))
            for w, n in c.items():
                if w in GENERIC or len(w) < 3:
                    continue
                if n >= min_tools and n / total[w] >= purity:
                    words.add(w)
            self.vocab[server] = words

    def affinity(self, text: str) -> dict[str, int]:
        # Words inside a file name, path, URL or email are not app mentions:
        # "docker-compose.yml" is a file to edit, not a request for the docker server.
        if self.literal_mode == "regex":
            toks = set(tokenize(strip_entities(text)))
        else:
            from quiver.grounding import strip_literals

            toks = set(tokenize(strip_literals(text)))
        out = {s: len(toks & v) for s, v in self.vocab.items()}
        return {s: n for s, n in out.items() if n}


# ---------------------------------------------------------------- entities

_LITERAL = re.compile(
    r"\bhttps?://\S+|\b[\w.+-]+@[\w-]+\.[\w.]+\b|(?:\./|/)?[\w.-]+/[\w./-]+"
    r"|\b[\w-]+\.(?:py|js|ts|tsx|json|ya?ml|toml|md|txt|csv|sql|cfg|ini|lock|conf|xml|html|env)\b",
    re.IGNORECASE,
)


def strip_entities(text: str) -> str:
    return _LITERAL.sub(" ", text)


ENTITY_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("url", re.compile(r"\bhttps?://\S+|\b[a-z0-9-]+\.(?:com|org|net|io|dev|app|ai|co)\b", re.IGNORECASE)),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
    ("channel", re.compile(r"(?<![\w&])#[a-z][\w-]+")),
    ("ticket_key", re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b")),
    ("pr_number", re.compile(r"\b(?:PR|pull request|pr)\s*#?\d+\b")),
    ("issue_number", re.compile(r"\bissue\s*#?\d+\b", re.IGNORECASE)),
    ("path", re.compile(r"(?:\./|/|\b)[\w.-]+/[\w./-]+|\b[\w-]+\.(?:py|js|ts|tsx|json|ya?ml|toml|md|txt|csv|env|sql|cfg|ini|lock)\b")),
    ("time", re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\b(?:tomorrow|today|tonight|monday|tuesday|wednesday|thursday|friday|saturday|sunday|next week|this week)\b", re.IGNORECASE)),
    ("port", re.compile(r"\bport\s+\d{2,5}\b", re.IGNORECASE)),
    ("table", re.compile(r"\b\w+\s+table\b", re.IGNORECASE)),
    ("command", re.compile(r"`[^`]+`|\b(?:npm|pip|pytest|make|cargo|go|uv|yarn|pnpm)\s+\w+", re.IGNORECASE)),
]

# Which parameter-name words accept which entity.
ENTITY_PARAMS: dict[str, set[str]] = {
    "url": {"url", "uri", "link", "href"},
    "email": {"email", "attendee", "attendees", "assignee", "reviewer", "reviewers"},
    "channel": {"channel", "channel_id"},
    "ticket_key": {"issue_key", "key", "jira"},
    "pr_number": {"pull_number", "pr", "pull"},
    "issue_number": {"issue_number"},
    "path": {"path", "file", "filename", "source", "destination", "files"},
    "time": {"start", "end", "time_min", "time_max", "time", "date", "when", "duration_minutes"},
    "port": {"ports", "port"},
    "table": {"table", "sql"},
    "command": {"command", "cmd"},
}


def extract_entities(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for kind, rx in ENTITY_PATTERNS:
        found = rx.findall(text)
        if found:
            out[kind] = found
    if "url" in out and "email" in out:  # the domain of an email is not a URL
        out["url"] = [u for u in out["url"] if not any(u in e for e in out["email"])] or out.pop("url")
        if not out.get("url"):
            out.pop("url", None)
    return out


def _param_words(rec: ToolRecord) -> set[str]:
    words = set()
    for p in rec.param_names:
        words.add(p.lower())
        words.update(w.lower() for w in split_identifier(p).split())
    return words


def affordance(rec: ToolRecord, entities: dict[str, list[str]]) -> int:
    pw = _param_words(rec)
    return sum(1 for kind in entities if ENTITY_PARAMS.get(kind, set()) & pw)


# ---------------------------------------------------------------- prerequisites

# Words that describe *that* a value is an identifier, not *what* it identifies.
ID_WORDS = set(tokenize("id ids identifier unique number key exact target reference format value e g the of in"))
ID_PARAM = re.compile(r"(?:^|_)(id|key|ts|ref|number|sha|cursor)$")
PRODUCER_PREFIX = ("list", "search", "get", "find", "snapshot", "describe", "query")


def required_ids(rec: ToolRecord) -> list[str]:
    req = (rec.input_schema or {}).get("required") or []
    return [p for p in req if ID_PARAM.search(p.lower())]


def names_a_read(rec: ToolRecord) -> bool:
    """The tool's name starts with a read verb ("list_issues", "slack_get_history")."""
    toks = [w.lower() for w in split_identifier(rec.name).split()]
    return any(t.startswith(PRODUCER_PREFIX) for t in toks[:2])


def _is_producer(rec: ToolRecord) -> bool:
    return names_a_read(rec) or rec.read_only is True


def is_read_only(rec: ToolRecord) -> bool:
    """Whether calling the tool only reads. The server's annotations decide when present
    (``readOnlyHint``; a ``destructiveHint`` rules it out); otherwise the name's verb does."""
    ann = rec.annotations or {}
    if ann.get("destructiveHint") is True:
        return False
    if rec.read_only is not None:
        return rec.read_only
    return names_a_read(rec)


_WORDS_CACHE: OrderedDict[int, frozenset[str]] = OrderedDict()


def catalog_words(catalog: Catalog) -> frozenset[str]:
    """Lowercase words of every server and tool name in the catalog."""
    key = catalog.version  # never id(): ids of freed catalogs are reused
    hit = _WORDS_CACHE.get(key)
    if hit is None:
        words: set[str] = set()
        for r in catalog:
            words.update(w.lower() for w in split_identifier(f"{r.server} {r.name}").split())
        hit = _WORDS_CACHE[key] = frozenset(words)
        while len(_WORDS_CACHE) > 16:
            _WORDS_CACHE.popitem(last=False)
    else:
        _WORDS_CACHE.move_to_end(key)
    return hit


def names_something(text: str, known: set[str] | frozenset[str] = frozenset()) -> bool:
    """True when the request names a specific thing ("Breaking Bad", "Priya", "the 'billing'
    repo"), whose ID is then found by searching for that name rather than by listing.

    A name is a quoted phrase, or a capitalised word that does not start a sentence and is
    not one of the catalog's own words (``known``: server and tool vocabulary, so "Slack"
    or "GitHub" never count as naming a thing).
    """
    words = text.split()
    sentence_start = True
    for i, raw in enumerate(words):
        core = raw.strip("()[]{}<>,;:!?")
        if len(core) >= 4 and core[0] in "'\"" and core[-1] == core[0]:
            return True
        if i + 1 < len(words) and core[:1] in "'\"" and any(w.rstrip(",.;:!?").endswith(core[0]) for w in words[i + 1:i + 6]):
            return True
        bare = core.strip("'\".")
        if (not sentence_start and len(bare) > 1 and bare[0].isupper() and bare[1:].islower()
                and bare.isalpha() and bare.lower() not in known):
            return True
        sentence_start = raw.endswith((".", "!", "?", ":"))
    return False


_PRODUCERS_CACHE: OrderedDict[tuple[int, str], list[ToolRecord]] = OrderedDict()


def _server_producers(catalog: Catalog, server: str) -> list[ToolRecord]:
    """The server's reader tools, in catalog order (cached per catalog version)."""
    key = (catalog.version, server)
    hit = _PRODUCERS_CACHE.get(key)
    if hit is None:
        hit = _PRODUCERS_CACHE[key] = [r for r in catalog if r.server == server and _is_producer(r)]
        while len(_PRODUCERS_CACHE) > 256:
            _PRODUCERS_CACHE.popitem(last=False)
    return hit


def producers_for(rec: ToolRecord, param: str, catalog: Catalog, text: str = "",
                  observed: list[str] | None = None) -> list[ToolRecord]:
    """Tools likely to output ``param`` for ``rec``.

    ``observed`` (from usage memory) lists tools whose output has really been passed into
    this parameter; that evidence wins. Otherwise the schemas decide: same-server readers
    that need no ID of their own, matched on what the parameter's name and documentation
    say it identifies.
    """
    if observed:
        found = [r for q in observed if (r := catalog.get(q)) is not None]
        if found:
            return found
    by_name = names_something(text, catalog_words(catalog)) if text else False
    base = re.sub(ID_PARAM, "", param.lower())
    noun = set(tokenize(base)) - GENERIC
    # What the ID names, in the server's own words: "thread_ts" is "the timestamp of the
    # parent message", "ref" is "element reference from the page snapshot". These nouns
    # count too, so no alias table is needed.
    prop = ((rec.input_schema or {}).get("properties") or {}).get(param) or {}
    described = set(tokenize(str(prop.get("description") or ""))) - ID_WORDS - set(tokenize(rec.server))
    described -= {t for t in described if t.isdigit()}
    noun |= described
    candidates = [r for r in _server_producers(catalog, rec.server) if r.qualified != rec.qualified]
    scored = []
    for r in candidates:
        # A reader that needs the very ID we want cannot produce it.
        if param in required_ids(r):
            continue
        rt = set(tokenize(f"{r.name} {r.description}"))
        overlap = len(noun & rt) if noun else 0
        name_overlap = len(noun & set(tokenize(r.name))) if noun else 0
        # "ref"/"ts"-style params with no noun: fall back to a snapshot/history-style reader.
        generic_reader = not noun and bool({"snapshot", "history", "list"} & set(tokenize(r.name)))
        score = 2 * name_overlap + overlap + (1 if generic_reader else 0)
        if score:
            # Prefer list/search over get (a get usually needs the same ID).
            ntoks = [w.lower() for w in split_identifier(r.name).split()]
            if {"list", "search", "find", "snapshot"} & set(ntoks[:3]) or "list" in r.name.lower():
                score += 1
            # A reader that needs an ID of its own is a longer route: rank it after direct ones.
            if required_ids(r):
                score -= 1
            # A request that names the thing ("shows like Breaking Bad") finds its ID by search.
            if by_name and {"search", "find", "lookup"} & set(ntoks[:3]):
                score += 2
            scored.append((score, r.qualified, r))
    if not scored:
        # No reader names the ID's noun ("job_id", but the reader lists workflow *runs*):
        # fall back to the reader whose description shares the most specific words with
        # the consumer's own description ("GitHub Actions", "CI").
        want = set(tokenize(f"{rec.name} {rec.description}")) - GENERIC - set(tokenize(rec.server))
        for r in candidates:
            if param in required_ids(r):
                continue
            ov = len(want & (set(tokenize(f"{r.name} {r.description}")) - GENERIC))
            if ov >= 2:
                bonus = 1 if r.name.lower().startswith(("list", "search", "find")) else 0
                scored.append((ov + bonus, r.qualified, r))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [r for _s, _q, r in scored[:1]]


def supplied(param: str, entities: dict[str, list[str]], text: str) -> bool:
    p = param.lower()
    for kind, names in ENTITY_PARAMS.items():
        if kind in entities and (p in names or any(n in p for n in names if len(n) > 3)):
            return True
    # A bare number in the request can satisfy *_number / *_id.
    if re.search(r"\b\d+\b", text) and p.endswith(("number", "_id")):
        return bool(re.search(rf"\b{re.escape(p.split('_')[0])}\w*\s*#?\d+", text, re.IGNORECASE))
    return False
