"""Optional dense retrieval.

Backends are pluggable. ``fastembed`` runs small ONNX embedding models on CPU with no
GPU and no torch. ``none`` disables the dense path (BM25 only). Vectors are cached on
disk by tool fingerprint, so restarts don't re-embed an unchanged catalog.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Protocol

from quiver.catalog import ToolRecord

log = logging.getLogger(__name__)

DEFAULT_MODEL = "snowflake/snowflake-arctic-embed-m"
QUERY_PREFIX = "Represent this request for finding the tools that can do it: "
# Models that were trained with their own query instruction format.
QUERY_PREFIXES = {
    "Qwen/Qwen3-Embedding-0.6B": "Instruct: Given a user request, retrieve the tools needed to carry it out\nQuery: ",
    "Qwen/Qwen3-Embedding-0.6B-Q": "Instruct: Given a user request, retrieve the tools needed to carry it out\nQuery: ",
    "nomic-ai/nomic-embed-text-v1.5": "search_query: ",
    "nomic-ai/nomic-embed-text-v1.5-Q": "search_query: ",
    "snowflake/snowflake-arctic-embed-m": "Represent this sentence for searching relevant passages: ",
    "snowflake/snowflake-arctic-embed-s": "Represent this sentence for searching relevant passages: ",
    "mixedbread-ai/mxbai-embed-large-v1": "Represent this sentence for searching relevant passages: ",
}
DOC_PREFIXES = {"nomic-ai/nomic-embed-text-v1.5": "search_document: ", "nomic-ai/nomic-embed-text-v1.5-Q": "search_document: "}


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def doc_text(rec: ToolRecord) -> str:
    parts = [f"{rec.server} {rec.name}", rec.title or "", rec.description or ""]
    if rec.param_names:
        parts.append("parameters: " + ", ".join(rec.param_names))
    if rec.expansions:
        parts.append("examples: " + " | ".join(rec.expansions[:8]))
    return "\n".join(p for p in parts if p)


class FastEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding  # optional dependency

        self._model = TextEmbedding(model_name=model, cache_dir=cache_dir)
        self.name = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        pre = DOC_PREFIXES.get(self.name, "")
        return [list(map(float, v)) for v in self._model.embed([pre + t for t in texts])]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        pre = QUERY_PREFIXES.get(self.name, QUERY_PREFIX)
        return [[float(x) for x in v] for v in self._model.embed([pre + t for t in texts])]


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class DenseIndex:
    def __init__(self, embedder: Embedder, cache_path: Path | None = None) -> None:
        self.embedder = embedder
        self.cache_path = cache_path
        self._keys: list[str] = []
        self._vecs: list[list[float]] = []
        self._matrix = None  # numpy matrix of the vectors, when numpy is available
        self._qcache: dict[str, list[float]] = {}  # query text -> normalised vector

    def _load_cache(self) -> dict[str, list[float]]:
        if self.cache_path and self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text())
            except Exception:  # corrupt cache: rebuild
                return {}
        return {}

    def build(self, records: list[ToolRecord]) -> None:
        cache = self._load_cache()
        model = getattr(self.embedder, "name", "custom")
        todo = [r for r in records if f"{model}:{r.fingerprint()}:{len(r.expansions)}" not in cache]
        if todo:
            vecs = self.embedder.embed_documents([doc_text(r) for r in todo])
            for r, v in zip(todo, vecs, strict=True):
                cache[f"{model}:{r.fingerprint()}:{len(r.expansions)}"] = _norm(v)
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(cache))
        self._keys = [r.qualified for r in records]
        self._vecs = [cache[f"{model}:{r.fingerprint()}:{len(r.expansions)}"] for r in records]
        try:
            import numpy as np

            self._matrix = np.asarray(self._vecs, dtype="float32") if self._vecs else None
        except ImportError:
            self._matrix = None

    def prime(self, queries: list[str]) -> None:
        """Embed several queries in one batch (a plan searches the task and each step)."""
        todo = list(dict.fromkeys(q for q in queries if q not in self._qcache))
        if not todo:
            return
        many = getattr(self.embedder, "embed_queries", None)
        vecs = many(todo) if many else [self.embedder.embed_query(q) for q in todo]
        if len(self._qcache) > 2048:
            self._qcache.clear()
        for q, v in zip(todo, vecs, strict=True):
            self._qcache[q] = _norm(v)

    def search(self, query: str, limit: int = 120) -> list[tuple[str, float]]:
        if not self._keys:
            return []
        self.prime([query])
        q = self._qcache[query]
        if self._matrix is not None:
            import numpy as np

            sims = self._matrix @ np.asarray(q, dtype="float32")
            n = min(limit, len(self._keys))
            idx = np.argpartition(-sims, n - 1)[:n] if n < len(self._keys) else np.arange(len(self._keys))
            scored = [(self._keys[i], float(sims[i])) for i in idx]
        else:
            scored = [(k, sum(a * b for a, b in zip(q, v))) for k, v in zip(self._keys, self._vecs)]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:limit]


def make_embedder(backend: str, model: str | None, cache_dir: str | None) -> Embedder | None:
    if backend in ("none", "", None):
        return None
    if backend == "fastembed":
        try:
            return FastEmbedder(model or DEFAULT_MODEL, cache_dir=cache_dir)
        except ImportError:
            log.warning("fastembed is not installed (pip install 'quiver-mcp[dense]'); using BM25 only")
            return None
    raise ValueError(f"unknown dense backend {backend!r}")
