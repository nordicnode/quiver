"""A small, dependency-free BM25 index with field weighting.

Fields are weighted by repetition, which is the standard BM25F approximation: a tool's
name counts three times, its parameter names twice, everything else once. Parameters
follow the SIGOPS ATC 2026 MCP Gateway (k1=1.2, b=0.75).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from quiver.catalog import ToolRecord
from quiver.text import expand_query, tokenize

FIELD_WEIGHTS = {"name": 3, "server": 1, "params": 2, "description": 1, "param_desc": 1, "expansions": 1}


def tool_tokens(rec: ToolRecord, learned: list[tuple[str, float]] | None = None) -> list[str]:
    fields = {
        "name": rec.name + " " + (rec.title or ""),
        "server": rec.server,
        "params": " ".join(rec.param_names),
        "description": rec.description or "",
        "param_desc": rec.param_descriptions(),
        "expansions": " ".join(rec.expansions),
    }
    toks: list[str] = []
    for f, text in fields.items():
        t = tokenize(text)
        toks.extend(t * FIELD_WEIGHTS[f])
    # Learned-sparse document expansion: words the model says belong to this tool.
    for word, w in learned or ():
        toks.extend(tokenize(word) * max(1, round(w * 2)))
    return toks


@dataclass
class _Doc:
    key: str
    tf: Counter
    length: int


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75, lexicon_mode: str | None = None) -> None:
        import os

        self.k1, self.b = k1, b
        # How request words that tools never use get bridged: "none", "learned" (from each
        # tool's example requests, see quiver.lexicon) or "hand" (the old word list).
        # The default comes from the retriever: with a meaning-based path (dense or learned
        # sparse) BM25 runs plain, because the hand list scored the same as none on the blind
        # set and on four outside ToolRet sets and only helped on the sets it was written
        # against. Keyword-only installs still need some bridge for paraphrase.
        self.lexicon_mode = lexicon_mode or os.environ.get("QUIVER_LEXICON", "hand")
        self.lexicon = None
        self.doc_expander = None  # a SparseIndex: adds learned terms to each tool at index time
        self._docs: list[_Doc] = []
        self._df: Counter = Counter()
        self._post: dict[str, list[int]] = {}  # term -> indices of the docs that contain it
        self._avgdl = 0.0

    def build(self, records: list[ToolRecord]) -> None:
        self._docs = []
        self._df = Counter()
        self._post = {}
        learned = self.doc_expander.expansion_terms(records) if self.doc_expander else {}
        for r in records:
            toks = tool_tokens(r, learned.get(r.qualified))
            tf = Counter(toks)
            for term in tf:
                self._post.setdefault(term, []).append(len(self._docs))
            self._docs.append(_Doc(r.qualified, tf, len(toks)))
            self._df.update(tf.keys())
        self._avgdl = (sum(d.length for d in self._docs) / len(self._docs)) if self._docs else 0.0
        if self.lexicon_mode.startswith("learned"):
            from quiver.lexicon import Lexicon, tool_text

            pairs = [(ex, tool_text(r), r.server) for r in records for ex in r.expansions]
            # A link must hold for at least two tools, so one tool's quirks never generalise.
            lex = Lexicon.fit(pairs, min_count=2, min_lift=2.0, top=4, min_df=2) if pairs else Lexicon()
            if self.lexicon_mode == "learned+shipped":
                lex = Lexicon.shipped().merged(lex)
            self.lexicon = lex

    def _idf(self, term: str) -> float:
        n = len(self._docs)
        df = self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, limit: int = 120, expand: bool = True) -> list[tuple[str, float]]:
        q = tokenize(query)
        weights: dict[str, float] = {}
        for t in q:
            weights[t] = weights.get(t, 0.0) + 1.0
        if expand and self.lexicon_mode == "hand":
            # Lexicon expansions count half as much as the user's own words.
            for t in tokenize(expand_query(query))[len(q):]:
                if t not in weights:
                    weights[t] = 0.5
        elif expand and self.lexicon is not None:
            for t, w in self.lexicon.expand(query).items():
                if t not in weights:
                    weights[t] = 0.5 * w
        if not weights or not self._docs:
            return []
        # Inverted index: only documents that contain a query term are scored. Terms are
        # added in the same order for every document, so the sums are the same floats a
        # scan over all documents gives.
        acc: dict[int, float] = {}
        for term, w in weights.items():
            post = self._post.get(term)
            if not post:
                continue
            idf = w * self._idf(term)
            for i in post:
                d = self._docs[i]
                f = d.tf[term]
                denom = f + self.k1 * (1 - self.b + self.b * d.length / (self._avgdl or 1))
                acc[i] = acc.get(i, 0.0) + idf * (f * (self.k1 + 1)) / denom
        scores = [(self._docs[i].key, s) for i, s in acc.items() if s > 0]
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:limit]
