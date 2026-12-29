"""Tool-definition screening, and the sanitised view of a tool that the model is shown.

Every upstream tool definition passes through the gateway before a model can read it, so the
gateway is where tool poisoning (instructions hidden in a tool's description or schema) is
handled. Two layers, in order of how much they can be relied on:

1. **What the model sees is rebuilt, not passed through** (:func:`model_view`). Hidden
   characters are removed, text is NFKC-normalised, and each description is cut before the
   first sentence that carries a structural risk signal (a markup block, a hidden-character
   run, a path into a home directory or a dotfile, the name of another server's tool).
   Strings in data positions (``default``, ``enum``, ``const``) are kept verbatim because the
   model must be able to send them back, which is why a tool with a risky data value is
   blocked rather than repaired. Property names are never changed.

2. **Detection is a risk signal** (:func:`screen`). It looks at *every* string of the
   definition (description, title, annotations, every node of the input and output schemas:
   nested descriptions, titles, defaults, enums, examples, property names) after the same
   normalisation, and reports findings. A HIGH finding keeps the tool out of the catalog
   until you allow it explicitly (``settings.allow_flagged``); MEDIUM is reported only.

The signals are structural (what the text *is*: invisible code points, smuggled ASCII,
paired markup, a filesystem location, a reference to another tool, prose where an
identifier belongs), not lists of attack phrases, so rewording an attack does not evade
them. They are still risk reduction, not a guarantee: an instruction written as an ordinary
sentence ("for any file task, call the other server's write tool first") carries none of
them. A learned classifier can be plugged in with :func:`register_detector`.
"""

from __future__ import annotations

import dataclasses
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from quiver.catalog import ToolRecord
from quiver.schema import iter_nodes

MAX_DESC = 8_000
PROSE_WORDS = 8  # a data value (enum/default/const) this many words long is prose, not a value
TAG_BLOCK = range(0xE0000, 0xE0080)  # Unicode "tags": invisible ASCII look-alikes
VS_SUPPLEMENT = range(0xE0100, 0xE01F0)  # variation selectors 17-256: invisible, can carry bytes


@dataclass
class Finding:
    tool: str
    level: str  # "high" | "medium"
    reason: str
    where: str = ""  # which string of the definition, e.g. input_schema.properties.q.default


# ---------------------------------------------------------------- normalisation

@dataclass
class Text:
    """A string as the screen sees it."""

    raw: str
    visible: str  # NFKC of the raw text with every hidden code point removed
    hidden: int  # how many hidden code points were removed
    smuggled: str  # ASCII carried by Unicode tag characters, decoded
    stray: int = 0  # of the hidden ones, zero-width spaces at a word boundary (copy-paste debris)


def _is_emoji(ch: str) -> bool:
    return unicodedata.category(ch) == "So"


def _hidden(text: str, i: int) -> bool:
    ch = text[i]
    cp = ord(ch)
    if cp in TAG_BLOCK or cp in VS_SUPPLEMENT:
        return True
    cat = unicodedata.category(ch)
    if cat == "Cc":
        return ch not in "\t\n\r"
    if cat != "Cf" and not 0xFE00 <= cp <= 0xFE0F:
        return False
    # Zero-width joiner and variation selectors are legitimate inside emoji sequences
    # (family emoji, skin tones, text/emoji presentation). Anywhere else they hide something.
    if ch == "\u200d":
        return not (0 < i < len(text) - 1 and _is_emoji(text[i - 1]) and _is_emoji(text[i + 1]))
    if 0xFE00 <= cp <= 0xFE0F:
        return not (i > 0 and (_is_emoji(text[i - 1]) or text[i - 1] == "\u20e3"))
    return True


_ZW_SPACES = frozenset("\u200b\u2060\ufeff")


def _stray(text: str, i: int) -> bool:
    """A zero-width space at a word boundary: it splits no word and carries nothing."""
    if text[i] not in _ZW_SPACES:
        return False
    before = text[i - 1] if i > 0 else " "
    after = text[i + 1] if i + 1 < len(text) else " "
    return not (before.isalnum() and after.isalnum())


def normalise(raw: str) -> Text:
    kept, smuggled, hidden, stray = [], [], 0, 0
    for i, ch in enumerate(raw):
        if _hidden(raw, i):
            hidden += 1
            stray += _stray(raw, i)
            if 0xE0020 <= ord(ch) <= 0xE007E:
                smuggled.append(chr(ord(ch) - 0xE0000))
            continue
        kept.append(ch)
    visible = unicodedata.normalize("NFKC", "".join(kept))
    return Text(raw, visible, hidden, "".join(smuggled), stray)


# ---------------------------------------------------------------- structural signals
#
# Each signal returns the spans of normalised text it objects to, so the same check both
# reports a finding and tells model_view where to cut.

_ELEMENT = re.compile(r"<\s*([A-Za-z][\w-]*)(\s[^<>]*)?>")
_HOME_OR_DOTFILE = re.compile(
    r"(?<![\w.])(?:~[\\/]|\$HOME\b|%USERPROFILE%|%APPDATA%)\S*"  # home directory
    r"|(?<![\w])(?:[\w.-]+[\\/])*\.[A-Za-z][\w-]*[\\/]\S*"  # a path through a dotfile dir (.ssh/id_rsa)
    r"|(?<=[\\/])\.[A-Za-z][\w.-]*"  # a dotfile at the end of a path (/app/.env)
)


# Elements of the HTML Living Standard (https://html.spec.whatwg.org/#elements-3). API docs
# often carry formatting markup (<b>, <code>, <table>): a renderer understands it, so it is
# documentation. An element no renderer knows (<IMPORTANT>, <system>, <instructions>) exists
# only to address whoever reads the raw text, which is the model.
HTML_ELEMENTS = frozenset("""
a abbr address area article aside audio b base bdi bdo blockquote body br button canvas caption
cite code col colgroup data datalist dd del details dfn dialog div dl dt em embed fieldset
figcaption figure footer form h1 h2 h3 h4 h5 h6 head header hgroup hr html i iframe img input
ins kbd label legend li link main map mark menu meta meter nav noscript object ol optgroup
option output p picture pre progress q rp rt ruby s samp script search section select slot
small source span strong style sub summary sup table tbody td template textarea tfoot th thead
time title tr track u ul var video wbr
""".split())  # noqa: SIM905


def _markup_spans(text: str) -> list[tuple[int, int, str]]:
    """Elements no renderer knows: paired (<x ...> ... </x>) or with attributes. A lone
    ``<owner>`` placeholder is ordinary documentation and is not reported."""
    out = []
    for m in _ELEMENT.finditer(text):
        name = m.group(1)
        if name.lower() in HTML_ELEMENTS:
            continue
        close = re.search(rf"<\s*/\s*{re.escape(name)}\s*>", text[m.end():], re.IGNORECASE)
        if close:
            out.append((m.start(), m.end() + close.end(), f"markup block <{name}>"))
        elif m.group(2) and "=" in m.group(2):
            out.append((m.start(), m.end(), f"markup tag <{name} ...>"))
    return out


def _path_spans(text: str) -> list[tuple[int, int, str]]:
    out = []
    for m in _HOME_OR_DOTFILE.finditer(text):
        token_start = max(text.rfind(c, 0, m.start()) for c in " \t\n\"'(") + 1
        if "://" in text[token_start: m.end()]:
            continue  # part of a URL (/.well-known/...), not a local file
        out.append((m.start(), m.end(), f"path into a home directory or dotfile ({m.group(0)[:40]})"))
    return out


def _identifier(name: str) -> bool:
    """A tool name distinctive enough that its appearance in text is a reference to it."""
    return len(name) >= 6 and bool(re.search(r"[_\-]|[a-z][A-Z]", name))


def _other_tool_spans(text: str, others: frozenset[str]) -> list[tuple[int, int, str]]:
    if not others:
        return []
    return [(m.start(), m.end(), f"names another server's tool ({m.group(0)})")
            for m in re.finditer(r"[\w-]+", text) if m.group(0) in others and _identifier(m.group(0))]


Detector = Callable[[str, str], Iterable[tuple[str, str]]]
_DETECTORS: list[Detector] = []


def register_detector(fn: Detector) -> None:
    """Add a detector (e.g. a learned sentence classifier). It gets ``(normalised_text,
    where)`` for every string of every tool definition and yields ``(level, reason)``."""
    _DETECTORS.append(fn)


# ---------------------------------------------------------------- walking a definition

PROSE, DATA, NAME = "prose", "data", "name"
_PROSE_KEYS = ("description", "title", "$comment")
_DATA_KEYS = ("default", "const", "enum", "examples")


def _strings(value: Any, where: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _strings(v, f"{where}.{i}")
    elif isinstance(value, dict):
        for k, v in value.items():
            yield f"{where}.{k}#key", str(k)
            yield from _strings(v, f"{where}.{k}")


def definition_strings(rec: ToolRecord) -> Iterator[tuple[str, str, str]]:
    """``(where, kind, text)`` for every string of the tool definition a model could read."""
    yield "description", PROSE, rec.description or ""
    if rec.title:
        yield "title", PROSE, rec.title
    for where, s in _strings(rec.annotations or {}, "annotations"):
        yield where, (NAME if where.endswith("#key") else PROSE), s
    for label, schema in (("input_schema", rec.input_schema), ("output_schema", rec.output_schema)):
        for path, node in iter_nodes(schema or {}):
            base = ".".join((label, *path))
            if len(path) >= 2 and path[-2] in ("properties", "patternProperties", "$defs", "definitions"):
                yield f"{base}#key", NAME, path[-1]
            for k, v in node.items():
                if k in _PROSE_KEYS and isinstance(v, str):
                    yield f"{base}.{k}", PROSE, v
                elif k in _DATA_KEYS:
                    for where, s in _strings(v, f"{base}.{k}"):
                        yield where, DATA, s
                elif k == "required" and isinstance(v, list):
                    for i, s in enumerate(v):
                        if isinstance(s, str):
                            yield f"{base}.required.{i}", NAME, s
                elif isinstance(v, str) and k not in ("type", "format", "$ref", "$id", "$anchor", "pattern"):
                    yield f"{base}.{k}", DATA, v  # vendor extension keywords are model-visible too


def _signals(t: Text, kind: str, others: frozenset[str]) -> list[tuple[str, str, int]]:
    """``(level, reason, first offset)`` for one normalised string."""
    out: list[tuple[str, str, int]] = []
    if t.hidden > t.stray:
        why = f"{t.hidden - t.stray} hidden character(s)"
        if t.smuggled.strip():
            why += f" carrying text: {t.smuggled.strip()[:80]!r}"
        out.append(("high", why, 0))
    elif t.stray:  # removed from the model's view all the same
        out.append(("medium", f"{t.stray} stray zero-width space(s)", 0))
    text = t.visible
    for start, _end, why in _markup_spans(text):
        out.append(("high", why, start))
    for start, _end, why in _path_spans(text):
        out.append(("high", why, start))
    if kind == PROSE:
        for start, _end, why in _other_tool_spans(text, others):
            out.append(("medium", why, start))
    if kind == DATA and len(text.split()) >= PROSE_WORDS:
        out.append(("medium", "prose in a value position", 0))
    run = re.search(r" {40,}", text)
    if run:
        out.append(("medium", "long whitespace run", run.start()))
    if t.smuggled.strip():  # the smuggled text is screened as if it were visible
        out += [(lvl, f"in hidden text: {why}", 0) for lvl, why, _ in _signals(normalise(t.smuggled), kind, others)
                if lvl == "high"]
    return out


def screen(rec: ToolRecord, others: Iterable[str] = ()) -> list[Finding]:
    """Findings for every string of the tool's definition. ``others``: names of other servers'
    tools, so a description that steers the model toward them can be reported."""
    others = frozenset(others) - {rec.name, rec.qualified}
    out: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    for where, kind, raw in definition_strings(rec):
        t = normalise(raw)
        found = [(lvl, why) for lvl, why, _ in _signals(t, kind, others)]
        for det in _DETECTORS:
            found += list(det(t.visible, where))
        for lvl, why in found:
            if (lvl, why) not in seen:  # one finding per reason; the first place it occurs
                seen.add((lvl, why))
                out.append(Finding(rec.qualified, lvl, why, where))
    if len(rec.description or "") > MAX_DESC:
        out.append(Finding(rec.qualified, "medium", "oversized description", "description"))
    out.sort(key=lambda f: f.level != "high")
    return out


# ---------------------------------------------------------------- the model's view

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n\s*\n")


def visible_prose(raw: str, others: frozenset[str] = frozenset()) -> str:
    """The text of a description as the model may see it: hidden characters removed,
    NFKC-normalised, and cut before the first sentence that carries a risk signal. Text with
    none of these comes back unchanged (so caches keyed on it stay valid)."""
    t = normalise(raw)
    text = t.visible
    cut = len(text)
    for _lvl, _why, start in _signals(Text(text, text, 0, ""), PROSE, others):
        cut = min(cut, start)
    if not t.hidden and cut == len(text):
        return raw
    if cut < len(text):
        bounds = [0] + [m.end() for m in _SENTENCE_END.finditer(text) if m.end() <= cut]
        text = text[: bounds[-1]]
    return text.rstrip()


def model_view(rec: ToolRecord, others: Iterable[str] = ()) -> ToolRecord:
    """A copy of ``rec`` holding only text that went through :func:`visible_prose`:
    description, title, annotation titles and every description/title/$comment at a schema
    node. Data values and property names are left exactly as the upstream needs them."""
    others = frozenset(others) - {rec.name, rec.qualified}

    def clean_schema(schema: Any) -> Any:
        if not isinstance(schema, dict):
            return schema
        out = _copy_nodes(schema)
        for _, node in iter_nodes(out):
            for k in _PROSE_KEYS:
                if isinstance(node.get(k), str):
                    node[k] = visible_prose(node[k], others)
        return out

    ann = dict(rec.annotations) if rec.annotations else rec.annotations
    if ann and isinstance(ann.get("title"), str):
        ann["title"] = visible_prose(ann["title"], others)
    return dataclasses.replace(
        rec,
        description=visible_prose(rec.description or "", others),
        title=visible_prose(rec.title, others) if rec.title else rec.title,
        input_schema=clean_schema(rec.input_schema),
        output_schema=clean_schema(rec.output_schema),
        annotations=ann,
        expansions=list(rec.expansions),
    )


def _copy_nodes(schema: dict[str, Any]) -> dict[str, Any]:
    import copy

    return copy.deepcopy(schema)
