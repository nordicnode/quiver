"""Learned sparse retrieval: a neural replacement for hand-written synonym lists.

A learned sparse model (SPLADE family) writes each tool as weighted vocabulary terms,
*including terms the tool never uses* ("restart" also lights up "reboot", "bounce"). With an
inference-free model (OpenSearch neural-sparse doc-v3), only tool text goes through the
network, once, at index time. A request is just tokenised and weighted by IDF, so search
stays as cheap as BM25: no model call per request.

It is a third ranked list for reciprocal rank fusion, beside BM25 and dense.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from quiver.catalog import ToolRecord
from quiver.retrieval.dense import doc_text

log = logging.getLogger(__name__)

DEFAULT_SPARSE = "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte"


class SparseIndex:
    def __init__(self, model: str = DEFAULT_SPARSE, cache_dir: str | None = None,
                 cache_path: Path | None = None) -> None:
        from fastembed import SparseTextEmbedding  # optional dependency

        self.name = model
        from quiver.retrieval.download import announce_download

        with announce_download(model, SparseTextEmbedding.list_supported_models(), cache_dir, "sparse model"):
            self._model = SparseTextEmbedding(model_name=model, cache_dir=cache_dir)
        self._has_query_embed = hasattr(self._model, "query_embed")
        self.cache_path = cache_path
        self._keys: list[str] = []
        self._postings: dict[int, list[tuple[int, float]]] = {}

    def _cache(self) -> dict:
        if self.cache_path and self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text())
            except ValueError:
                return {}
        return {}

    def build(self, records: list[ToolRecord]) -> None:
        cache = self._cache()
        keyf = lambda r: f"{self.name}:{r.fingerprint()}:{len(r.expansions)}"
        todo = [r for r in records if keyf(r) not in cache]
        if todo:
            for r, e in zip(todo, self._model.embed([doc_text(r) for r in todo], batch_size=8), strict=True):
                cache[keyf(r)] = [e.indices.tolist(), [round(float(v), 4) for v in e.values]]
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(cache))
        self._keys = [r.qualified for r in records]
        self._postings = {}
        for i, r in enumerate(records):
            idx, vals = cache[keyf(r)]
            for t, v in zip(idx, vals, strict=True):
                self._postings.setdefault(t, []).append((i, v))

    def expansion_terms(self, records: list[ToolRecord], min_weight: float = 0.3,
                        top: int = 24) -> dict[str, list[tuple[str, float]]]:
        """The words the model adds to each tool that its own text does not contain
        ("restart a container" gains "reset", "reboot", "startup"). Used as document
        expansion inside BM25, the way doc2query is, so no extra ranked list is needed."""
        from quiver.text import tokenize

        self.build(records)
        tok = self._model.model.tokenizer
        rows: dict[int, list[tuple[str, float]]] = {}
        for t, plist in self._postings.items():
            word = tok.id_to_token(int(t)) or ""
            if not word.isalpha() or len(word) < 3:  # sub-word pieces and symbols
                continue
            for i, v in plist:
                if v >= min_weight:
                    rows.setdefault(i, []).append((word, v))
        out: dict[str, list[tuple[str, float]]] = {}
        for i, r in enumerate(records):
            own = set(tokenize(doc_text(r)))
            terms = sorted(rows.get(i, []), key=lambda x: -x[1])
            out[r.qualified] = [(w, v) for w, v in terms if tokenize(w) and tokenize(w)[0] not in own][:top]
        return out

    def _query(self, query: str):
        if self._has_query_embed:
            return next(iter(self._model.query_embed([query])))
        return next(iter(self._model.embed([query])))

    def search(self, query: str, limit: int = 120) -> list[tuple[str, float]]:
        if not self._keys:
            return []
        q = self._query(query)
        scores: dict[int, float] = {}
        for t, w in zip(q.indices.tolist(), q.values.tolist(), strict=True):
            for i, v in self._postings.get(t, ()):
                scores[i] = scores.get(i, 0.0) + w * v
        out = sorted(((self._keys[i], s) for i, s in scores.items() if s > 0), key=lambda x: (-x[1], x[0]))
        return out[:limit]
