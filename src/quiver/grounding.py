"""Learned literal grounding: match the values in a request to the parameters that take them.

Requests carry values: ``facebook/react``, ``PROJ-42``, ``2024-01-15``, ``#incidents``,
``port 8080``. A value points at the parameter that accepts it, and so at its tool and server.
Nothing here is a hand-written pattern or a list of parameter names. What each parameter accepts
is learned from what the catalog itself declares, and a value matches by its *shape*:

* **Shape.** Runs of upper-case letters, lower-case letters and digits each collapse to one
  symbol (``A``, ``a``, ``9``); punctuation stays as it is. ``facebook/react`` -> ``a/a``,
  ``PROJ-42`` -> ``A-99``, ``2024-01-15`` -> ``9999-99-99``. The *fine* shape keeps the
  length of digit runs (up to 4), the *coarse* shape does not (``A-9``).

* **What a parameter accepts** (its value evidence): ``default``, ``examples``, ``enum`` and
  ``const``; values quoted in its description (``e.g. "facebook/react"``); exemplars of its
  JSON Schema ``format`` (the standard's own vocabulary); its ``pattern`` (a value that fully
  matches the server's own pattern); its JSON type (an integer takes digits); values really
  passed to it in past calls (usage memory). A parameter with none of these borrows the
  shapes of the catalog's other parameters that share a word of its name ("repo_path" learns
  from every "*path*" parameter that shows examples).

* **Is a span a value for this parameter?** The log-likelihood ratio of its shape under the
  parameter's values against ordinary prose, learned from the catalog's own descriptions with
  quoted values removed: plain words (``a``) are common in prose and never ground; ``a/a`` is
  rare in prose and grounds where a parameter has shown it. The ratio is weighted by how
  specific the shape is across parameters (a shape half the catalog accepts says little).

* **Named values.** A word right next to a word of a parameter's name ("the #incidents
  channel", "port 8080", "the orders table", "issue 12") grounds to that parameter when its
  shape is possible there.

Everything is derived from the catalog (and usage), so it carries over to any set of servers.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from quiver.catalog import Catalog, ToolRecord
from quiver.text import STOPWORDS, TOOL_FILLER, split_identifier, tokenize

# JSON Schema's "format" vocabulary (draft 2020-12 §7.3) with one canonical value each: these are
# the standard's own definitions, not guesses about wording.
FORMAT_EXEMPLARS: dict[str, list[str]] = {
    "uri": ["https://example.com", "https://example.com/path"],
    "url": ["https://example.com", "https://example.com/path"],
    "uri-reference": ["https://example.com/path", "/path/to/item"], "iri": ["https://example.com/path"],
    "email": ["someone@example.com"], "idn-email": ["someone@example.com"],
    "date": ["2024-01-15"], "date-time": ["2024-01-15T14:30:00Z"], "time": ["14:30:00"],
    "uuid": ["123e4567-e89b-12d3-a456-426614174000"], "ipv4": ["192.168.0.1"], "ipv6": ["2001:db8::1"],
    "hostname": ["api.example.com"], "idn-hostname": ["api.example.com"],
}

_OPEN = "\"'`“‘"
_CLOSE = {"\"": "\"", "'": "'", "`": "`", "“": "”", "‘": "’"}
_EDGE = "([{<\"'`“”‘’"
_TRAIL = ")]}>\"'`“”‘’,.;:!?"


def shapes(text: str) -> tuple[str, str]:
    """The two levels a value is compared at: fine (digit-run lengths kept) and coarse."""
    return shape(text), shape(text, fine=False)


def shape(text: str, fine: bool = True) -> str:
    out: list[str] = []
    run_cls, run_len = "", 0

    def flush() -> None:
        if run_cls:
            out.append(run_cls * min(run_len, 4) if (fine and run_cls == "9") else run_cls)

    for ch in text:
        cls = "A" if ch.isupper() else "a" if ch.isalpha() else "9" if ch.isdigit() else ch
        if cls in ("A", "a", "9") and cls == run_cls:
            run_len += 1
            continue
        flush()
        if cls in ("A", "a", "9"):
            run_cls, run_len = cls, 1
        else:
            run_cls, run_len = "", 0
            out.append(cls)
    flush()
    return "".join(out)


def is_compound(text: str) -> bool:
    """A literal made of parts joined by punctuation (``docker-compose.yml``, ``a/b``)."""
    s = shape(text, fine=False)
    return any(c not in "Aa9" for c in s.strip(_TRAIL + _EDGE)) and len(s) >= 3


def quoted(text: str) -> list[str]:
    """Values between matching quotes. An opening quote must start a word and the closing one
    end it, so apostrophes inside words ("server's") are not quotes."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in _OPEN and (i == 0 or not text[i - 1].isalnum()):
            close = _CLOSE[ch]
            j = text.find(close, i + 1)
            while j != -1 and j + 1 < n and text[j + 1].isalnum():
                j = text.find(close, j + 1)
            if j != -1 and 0 < j - i - 1 <= 120:
                out.append(text[i + 1:j])
                i = j + 1
                continue
        i += 1
    return out


def strip_quoted(text: str) -> str:
    for q in quoted(text):
        text = text.replace(q, " ")
    return text


@dataclass
class Span:
    text: str
    index: int  # position among the request's words


def spans(text: str) -> list[Span]:
    words = text.split()
    out = []
    for i, w in enumerate(words):
        core = w.strip(_EDGE).rstrip(_TRAIL)
        if core:
            out.append(Span(core, i))
    n = len(words)
    for q in quoted(text):
        if " " in q.strip():
            out.append(Span(q.strip(), n))
    return out


def _scalars(v) -> list[str]:
    if isinstance(v, bool) or v is None:
        return []
    if isinstance(v, (int, float, str)):
        s = str(v).strip()
        return [s] if s and len(s) <= 200 else []
    if isinstance(v, list):
        return [x for item in v[:50] for x in _scalars(item)]
    return []


def _types(spec: dict) -> set[str]:
    t = spec.get("type")
    out = set(t) if isinstance(t, list) else {t} if isinstance(t, str) else set()
    for alt in (spec.get("anyOf") or []) + (spec.get("oneOf") or []):
        if isinstance(alt, dict):
            out |= _types(alt)
    if "array" in out and isinstance(spec.get("items"), dict):
        out |= _types(spec["items"])
    return out


@dataclass
class Param:
    tool: str  # qualified tool name
    server: str
    name: str
    name_tokens: frozenset[str]
    # Shape counts from declared/observed values at each level (fine, coarse).
    levels: tuple[Counter, Counter] = field(default_factory=lambda: (Counter(), Counter()))
    pattern: re.Pattern | None = None
    numeric: bool = False  # JSON type integer/number
    borrowed: bool = False  # evidence borrowed from other parameters' names

    @property
    def fine(self) -> Counter:
        return self.levels[0]

    def add(self, value_shapes: tuple[str, str], weight: float = 1.0) -> None:
        for lvl, sh in zip(self.levels, value_shapes, strict=True):
            lvl[sh] += weight

    def has_evidence(self) -> bool:
        return bool(self.fine) or self.pattern is not None or self.numeric


def _spec_values(spec: dict) -> list[str]:
    vals: list[str] = []
    for key in ("default", "const"):
        vals += _scalars(spec.get(key))
    for key in ("examples", "enum"):
        vals += _scalars(spec.get(key))
    vals += [q for q in quoted(str(spec.get("description") or "")) if q.strip()]
    fmt = spec.get("format")
    if isinstance(fmt, str):
        vals += FORMAT_EXEMPLARS.get(fmt.lower(), [])
    for alt in (spec.get("anyOf") or []) + (spec.get("oneOf") or []):
        if isinstance(alt, dict):
            vals += _spec_values({k: v for k, v in alt.items() if k != "description"})
    if isinstance(spec.get("items"), dict):
        vals += _spec_values({k: v for k, v in spec["items"].items() if k != "description"})
    return vals


def _name_tokens(name: str) -> frozenset[str]:
    return frozenset(t for t in tokenize(split_identifier(name)) if len(t) >= 2)


class Grounder:
    """Built once per catalog version (and usage-observed values)."""

    def __init__(self, catalog: Catalog, observed: dict[tuple[str, str], list[str]] | None = None) -> None:
        self.version = catalog.version
        self.params: list[Param] = []
        self.by_tool: dict[str, list[int]] = defaultdict(list)
        bg: tuple[Counter, Counter] = (Counter(), Counter())
        observed = observed or {}
        for rec in catalog:
            prose = [rec.description or ""]
            props = (rec.input_schema or {}).get("properties") or {}
            for pname, spec in props.items():
                if not isinstance(spec, dict):
                    continue
                prose.append(str(spec.get("description") or ""))
                p = Param(rec.qualified, rec.server, pname, _name_tokens(pname))
                for v in _spec_values(spec) + observed.get((rec.qualified, pname), []):
                    p.add(shapes(v))
                pat = spec.get("pattern")
                if isinstance(pat, str) and len(pat) <= 200:
                    try:
                        p.pattern = re.compile(pat)
                    except re.error:
                        p.pattern = None
                p.numeric = bool(_types(spec) & {"integer", "number"})
                self.by_tool[rec.qualified].append(len(self.params))
                self.params.append(p)
            for text in prose:
                for w in strip_quoted(text).split():
                    core = w.strip(_EDGE).rstrip(_TRAIL)
                    if core:
                        for c, sh in zip(bg, shapes(core), strict=True):
                            c[sh] += 1
        self._borrow()
        self.bg = [(c, sum(c.values())) for c in bg]
        self.V = [len(set(bg[lv]) | {s for p in self.params for s in p.levels[lv]}) + 1 for lv in range(2)]
        # Which parameters accept a shape at each level, for its specificity.
        self._accepting: dict[tuple[int, str], list[int]] = defaultdict(list)
        for i, p in enumerate(self.params):
            for lv in range(2):
                for s in p.levels[lv]:
                    self._accepting[(lv, s)].append(i)
        self._numeric = [i for i, p in enumerate(self.params) if p.numeric]
        self._patterned = [i for i, p in enumerate(self.params) if p.pattern is not None]
        # Parameter-name words, for named values ("port 8080").
        self._by_name_token: dict[str, list[int]] = defaultdict(list)
        for i, p in enumerate(self.params):
            for t in p.name_tokens:
                self._by_name_token[t].append(i)
        self.N = max(1, len(self.params))
        # Words of server and tool names: a span made of them mentions the catalog ("GitHub",
        # "Slack"), it is not a value for a parameter.
        self._catalog_words = frozenset(
            t for r in catalog for t in tokenize(split_identifier(f"{r.server} {r.name}")) + tokenize(r.server))

    def _borrow(self) -> None:
        """A parameter with no value evidence takes the average shape distribution of the
        parameters that share a word of its name, when parameters on at least two other servers
        show values for that word (independent evidence: one server's twin parameters are not)."""
        token_shapes: dict[str, list[tuple[str, Param]]] = defaultdict(list)
        for p in self.params:
            if p.fine and not p.borrowed:
                for t in p.name_tokens:
                    token_shapes[t].append((p.server, p))
        for p in self.params:
            if p.fine or p.numeric or p.pattern is not None:
                continue
            sources = []
            for t in p.name_tokens:
                src = [q for server, q in token_shapes.get(t, ()) if server != p.server]
                if len({q.server for q in src}) >= 2:
                    sources.append(src)
            if not sources:
                continue
            for src in sources:
                for q in src:
                    for lv in range(2):
                        tot = sum(q.levels[lv].values())
                        for sh, k in q.levels[lv].items():
                            # One example's worth of evidence in total, split over the sources.
                            p.levels[lv][sh] += k / tot / len(src) / len(sources)
            p.borrowed = True

    # ------------------------------------------------------------- scoring

    def _llr(self, p: Param, s: str, level: int) -> float:
        counts = p.levels[level]
        c = counts.get(s, 0.0)
        if c <= 0:
            return 0.0
        n = sum(counts.values())
        V = self.V[level]
        bg, bg_n = self.bg[level]
        pp = (c + 1.0) / (n + V)
        pb = (bg.get(s, 0) + 1.0) / (bg_n + V)
        return max(0.0, math.log(pp / pb))

    def _idf(self, n_accepting: int) -> float:
        return math.log(1 + self.N / (1 + n_accepting))

    def _shape_hits(self, text: str) -> dict[int, tuple[float, str]]:
        """Parameter index -> (grounding strength, how) of one span, by its shape. ``how`` is
        "shape" for declared, observed or borrowed values, "type" for the JSON type alone."""
        out: dict[int, tuple[float, str]] = {}
        levels = shapes(text)
        # A single run of one class (``orders``, ``Beijing``, ``USD``, ``666``) looks like any word
        # or number of the sentence; its shape says nothing about which parameter it is for
        # (word matches are lexical retrieval's job, numbers the JSON type's).
        compound = len(levels[1]) >= 2
        for level, s in enumerate(levels if compound else ()):
            acc = self._accepting.get((level, s), [])
            digits = text.isdigit()
            for i in acc:
                v = self._llr(self.params[i], s, level)
                if v > out.get(i, (0.0, ""))[0]:
                    # Digits for a numeric parameter say no more than its JSON type does.
                    out[i] = (v, "type" if digits and self.params[i].numeric else "shape")
        if text.isdigit():
            bg, bg_n = self.bg[1]
            pb = (bg.get("9", 0) + 1.0) / (bg_n + self.V[1])
            # An integer parameter accepts any run of digits: P(shape | param) = 1 at coarse level.
            v = max(0.0, math.log(1.0 / pb))
            for i in self._numeric:
                if i not in out:
                    out[i] = (v, "type")
        if len(text) <= 100:
            for i in self._patterned:
                pat = self.params[i].pattern
                if pat is not None and pat.fullmatch(text) and not self.params[i].fine:
                    out[i] = (max(out.get(i, (0.0, ""))[0], math.log(self.N)), "shape")
        return out

    def value_like(self, text: str) -> bool:
        """Its shape is rarer in the catalog's prose than under a model that knows nothing about
        values (uniform over shapes): ``#incidents``, ``feature-x``, ``PROJ-42`` are; ``orders``
        and ``Engineer`` are not."""
        bg, bg_n = self.bg[1]
        return (bg.get(shape(text, fine=False), 0) + 1.0) / (bg_n + self.V[1]) < 1.0 / self.V[1]

    def _possible(self, p: Param, text: str) -> bool:
        if p.numeric and not p.fine and p.pattern is None:
            return text.replace(".", "", 1).isdigit()
        if p.pattern is not None and not p.fine:
            return bool(p.pattern.fullmatch(text)) if len(text) <= 100 else False
        if p.fine and not p.borrowed:
            return any(sh in lvl for sh, lvl in zip(shapes(text), p.levels, strict=True))
        # Free text: only a span that looks like a value rather than a word of the sentence.
        return self.value_like(text)

    def _named_possible(self, p: Param, text: str) -> bool:
        """A value next to the parameter's own name. It must still look like a value: declaring
        an example like "users" for a table name does not make every word before "table" one."""
        if p.numeric and p.pattern is None and text.replace(".", "", 1).isdigit():
            return True
        if p.pattern is not None and not p.fine and len(text) <= 100 and p.pattern.fullmatch(text):
            return True
        return self._possible(p, text) and self.value_like(text)

    def ground(self, text: str) -> list[tuple[str, int, float, str]]:
        """Every (span, parameter index, strength, how) with strength > 0."""
        words = text.split()
        lowered = [tokenize(w) for w in words]
        out: list[tuple[str, int, float, str]] = []
        for sp in spans(text):
            own_toks = tokenize(sp.text)
            compact = "".join(c for c in sp.text.lower() if c.isalnum())
            if compact in self._catalog_words or (own_toks and all(t in self._catalog_words for t in own_toks)):
                continue
            for i, (v, how) in self._shape_hits(sp.text).items():
                out.append((sp.text, i, v, how))
            if sp.index >= len(words):
                continue
            low = sp.text.lower()
            if low in STOPWORDS or low in TOOL_FILLER or not any(c.isalnum() for c in sp.text):
                continue

            # A value next to a word of the parameter's name: "port 8080", "#design channel".
            own = set(lowered[sp.index])
            for j in (sp.index - 1, sp.index + 1):
                if 0 <= j < len(words):
                    for t in lowered[j]:
                        if t in own:
                            continue
                        cands = self._by_name_token.get(t, [])
                        if not cands:
                            continue
                        idf = self._idf(len(cands))
                        for i in cands:
                            if own & self.params[i].name_tokens:
                                continue  # "phone number": the span is the parameter's own name
                            if self._named_possible(self.params[i], sp.text):
                                out.append((sp.text, i, idf, "named"))
        return out

    # ------------------------------------------------------------- views

    def tool_scores(self, text: str) -> dict[str, float]:
        """Tool -> sum over spans of the best parameter match on that tool."""
        best: dict[tuple[str, str], float] = {}
        for span, i, v, how in self.ground(text):
            if how == "type":  # an integer parameter takes any number: that alone ranks nothing
                continue
            key = (self.params[i].tool, span)
            if v > best.get(key, 0.0):
                best[key] = v
        out: dict[str, float] = defaultdict(float)
        for (tool, _span), v in best.items():
            out[tool] += v
        return dict(out)

    def supplied(self, tool: str, param: str, text: str, hits=None) -> bool:
        hits = self.ground(text) if hits is None else hits
        return any(self.params[i].tool == tool and self.params[i].name == param for _s, i, _v, _h in hits)

    def named_servers(self, text: str, hits=None) -> dict[str, int]:
        """Servers named by a literal only their parameters take, from declared or observed
        values or a named value (not from the JSON type or borrowed evidence alone)."""
        hits = self.ground(text) if hits is None else hits
        by_span: dict[str, set[str]] = defaultdict(set)
        for span, i, _v, how in hits:
            p = self.params[i]
            specific = how == "named" or (how == "shape" and not p.borrowed)
            if specific:
                by_span[span].add(p.server)
        out: dict[str, int] = {}
        for servers in by_span.values():
            if len(servers) == 1:
                s = next(iter(servers))
                out[s] = out.get(s, 0) + 1
        return out


_CACHE: dict[int, Grounder] = {}


def grounder_for(catalog: Catalog, observed: dict | None = None, observed_version: int = 0) -> Grounder:
    key = hash((catalog.version, observed_version))
    g = _CACHE.get(key)
    if g is None:
        if len(_CACHE) > 8:
            _CACHE.clear()
        g = _CACHE[key] = Grounder(catalog, observed)
    return g


def strip_literals(text: str) -> str:
    """The request without its compound literals (paths, repos, file names, URLs, emails),
    whose words are values, not mentions of apps."""
    return " ".join(w for w in text.split() if not is_compound(w.strip(_EDGE).rstrip(_TRAIL)))


def tool_param_names(rec: ToolRecord) -> list[str]:
    return list(((rec.input_schema or {}).get("properties") or {}).keys())
