"""A learned query lexicon: which tool words a request word points to.

People ask for tools in words the tools never use ("bounce the api container" for a tool
described as "restart a container"). Instead of a hand-written synonym list, Quiver learns
these links from (request, tool) pairs:

* shipped: pairs from public tool-retrieval datasets (ToolRet training tasks), see
  ``scripts/train_lexicon.py``;
* per catalog: each tool's own example requests (``quiver expand``) paired with that tool.

For every request feature (a word, or a two-word phrase such as "tell me") that is absent
from the tool's own text, we count which tool words appear, then keep the links whose
lift over chance is high and that were seen often enough. It is a one-step statistical
translation model, the classic fix for the vocabulary gap in retrieval, and it needs no
regular expressions or word lists: the data decides what "bounce" or "tell me" means.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path

from quiver.text import STOPWORDS, TOOL_FILLER, split_identifier, stem, tokenize

_DATA = Path(__file__).resolve().parent / "data" / "lexicon.json"


def features(text: str) -> list[str]:
    """Request features: content words (stemmed), plus adjacent word pairs.

    Pairs keep function words, because their meaning lives there ("tell me" asks for an
    answer; "tell the team" asks for a message).
    """
    words = [w.lower() for w in split_identifier(text).split() if w.isalpha()]
    out = [stem(w) for w in words if w not in STOPWORDS and w not in TOOL_FILLER]
    out += [f"{a} {b}" for a, b in pairwise(words)
            if not (a in STOPWORDS and b in STOPWORDS)]
    return out


def tool_text(rec) -> str:
    """A tool's own words: name, description and parameter names (never its examples)."""
    return f"{rec.name} {rec.description or ''} {' '.join(rec.param_names)}"


class Lexicon:
    def __init__(self, links: dict[str, dict[str, float]] | None = None) -> None:
        self.links: dict[str, dict[str, float]] = links or {}

    # ---- learning ----------------------------------------------------------------------
    @classmethod
    def fit(cls, pairs: Iterable[tuple], *, min_count: int = 3, min_lift: float = 4.0,
            top: int = 4, min_df: int = 1, min_sources: int = 1) -> Lexicon:
        """Learn links from (request text, tool text[, source]) pairs.

        With several sources (datasets, catalogs), ``min_sources`` keeps only links that
        hold in that many independent ones, which removes one dataset's quirks.
        """
        co: dict[str, Counter] = defaultdict(Counter)
        support: dict[tuple[str, str], set] = defaultdict(set)
        fcount: Counter = Counter()
        tcount: Counter = Counter()
        n = 0
        for item in pairs:
            query, tool = item[0], item[1]
            src = item[2] if len(item) > 2 else ""
            tool_words = {t for t in tokenize(tool) if len(t) > 2 and t.isalpha()}
            if not tool_words:
                continue
            n += 1
            tcount.update(tool_words)
            feats = set(features(query))
            for f in feats:
                if f in tool_words:  # already matches lexically: nothing to learn
                    continue
                fcount[f] += 1
                co[f].update(tool_words)
                if min_sources > 1:
                    for t in tool_words:
                        support[(f, t)].add(src)
        links: dict[str, dict[str, float]] = {}
        for f, c in co.items():
            nf = fcount[f]
            if nf < min_count:
                continue
            scored = []
            for t, k in c.items():
                if k < min_count or tcount[t] < min_df:
                    continue
                if min_sources > 1 and len(support[(f, t)]) < min_sources:
                    continue
                lift = (k / nf) / (tcount[t] / n)  # P(t | f) / P(t)
                if lift >= min_lift:
                    # Weight: confidence that t appears given f, damped by how rare the evidence is.
                    scored.append((t, (k / nf) * math.log(lift)))
            if scored:
                scored.sort(key=lambda x: -x[1])
                links[f] = {t: round(w, 4) for t, w in scored[:top]}
        return cls(links)

    def merged(self, other: Lexicon, weight: float = 1.0) -> Lexicon:
        out = {f: dict(m) for f, m in self.links.items()}
        for f, m in other.links.items():
            slot = out.setdefault(f, {})
            for t, w in m.items():
                slot[t] = max(slot.get(t, 0.0), w * weight)
        return Lexicon(out)

    # ---- use ---------------------------------------------------------------------------
    def expand(self, query: str) -> dict[str, float]:
        """Extra query terms with weights in (0, 1]."""
        out: dict[str, float] = {}
        for f in features(query):
            for t, w in self.links.get(f, {}).items():
                out[t] = max(out.get(t, 0.0), min(1.0, w))
        return out

    # ---- storage -----------------------------------------------------------------------
    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.links, sort_keys=True, separators=(",", ":")))

    @classmethod
    def load(cls, path: Path) -> Lexicon:
        return cls(json.loads(path.read_text()))

    @classmethod
    def shipped(cls) -> Lexicon:
        return cls.load(_DATA) if _DATA.exists() else cls()
