"""Optional dense retrieval.

Backends are pluggable. ``fastembed`` runs small ONNX embedding models on CPU with no
GPU and no torch. ``none`` disables the dense path (BM25 only). ``auto`` uses fastembed
when it is installed and keyword search otherwise. Vectors are cached on disk by model
and embedded text, so restarts don't re-embed an unchanged catalog.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
from collections.abc import Mapping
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


def default_model() -> str:
    """The embedding model to use when none is configured: $QUIVER_DENSE_MODEL, else DEFAULT_MODEL.

    The value is a fastembed model name or a local directory holding an exported model
    (see scripts/train_retriever.py), which has a quiver_model.json next to its ONNX file.
    """
    return os.environ.get("QUIVER_DENSE_MODEL") or DEFAULT_MODEL


LOCAL_META = "quiver_model.json"


def _load_local(path: Path, cache_dir: str | None):
    """Register an exported local model with fastembed and load it from its directory."""
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    meta = json.loads((path / LOCAL_META).read_text())
    # The name carries the weights' hash, so vectors cached for an older training run are not reused.
    name = f"quiver-local/{path.name}-{meta['sha']}"
    if not any(m.get("model") == name for m in TextEmbedding.list_supported_models()):
        TextEmbedding.add_custom_model(
            model=name, pooling=PoolingType[meta["pooling"].upper()], normalization=meta.get("normalize", True),
            sources=ModelSource(hf=name), dim=int(meta["dim"]), model_file=meta["model_file"])
    model = TextEmbedding(model_name=name, cache_dir=cache_dir, specific_model_path=str(path))
    return model, name, meta.get("query_prefix", ""), meta.get("doc_prefix", "")


class FastEmbedder:
    def __init__(self, model: str | None = None, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding  # optional dependency

        model = model or default_model()
        local = Path(model).expanduser()
        if (local / LOCAL_META).is_file():
            self._model, self.name, self._qpre, self._dpre = _load_local(local, cache_dir)
        else:
            from quiver.retrieval.download import announce_download

            with announce_download(model, TextEmbedding.list_supported_models(), cache_dir, "embedding model"):
                self._model = TextEmbedding(model_name=model, cache_dir=cache_dir)
            self.name = model
            self._qpre = QUERY_PREFIXES.get(model, QUERY_PREFIX)
            self._dpre = DOC_PREFIXES.get(model, "")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        pre = self._dpre
        return [list(map(float, v)) for v in self._model.embed([pre + t for t in texts])]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        pre = self._qpre
        return [[float(x) for x in v] for v in self._model.embed([pre + t for t in texts])]


def _save_vectors(path: Path, cache: dict) -> None:
    """Content-keyed vectors: merge (union) into the file under its lock, so processes
    sharing the data directory add to one cache instead of replacing each other's."""
    from quiver.statefile import merge_keys, update_json

    try:
        update_json(path, lambda disk: merge_keys(disk, cache))
    except OSError as e:
        log.warning("could not write vector cache %s: %s", path, e)


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _cache_key(model: str, text: str) -> str:
    """Key a cached vector by the model and the exact text that was embedded.

    A tool fingerprint leaves out example requests, so it cannot identify the vector: two
    catalogs with different expansions for the same tool must not reuse each other's vectors.
    """
    return f"{model}:{hashlib.sha256(text.encode()).hexdigest()}"


def _example_cache_key(model: str, text: str) -> str:
    return f"ex:{_cache_key(model, text)}"


class DenseIndex:
    def __init__(self, embedder: Embedder, cache_path: Path | None = None, multi: bool = False,
                 multi_weight: float = 0.5) -> None:
        self.embedder = embedder
        # Multi-vector mode: besides the tool's own text, every example request is embedded
        # on its own, and a request scores a tool by its closest example (max-sim). One
        # blended vector averages away the specific ways people ask; separate vectors keep them.
        self.multi = multi
        self.multi_weight = multi_weight
        self._ex_matrix = None
        self._ex_owner = None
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
        texts = [doc_text(r) for r in records]
        keys = [_cache_key(model, t) for t in texts]
        todo = [(t, k) for t, k in zip(texts, keys, strict=True) if k not in cache]
        if todo:
            vecs = self.embedder.embed_documents([t for t, _ in todo])
            for (_text, key), v in zip(todo, vecs, strict=True):
                cache[key] = _norm(v)
            if self.cache_path:
                _save_vectors(self.cache_path, cache)
        self._keys = [r.qualified for r in records]
        self._vecs = [cache[key] for key in keys]
        try:
            import numpy as np

            self._matrix = np.asarray(self._vecs, dtype="float32") if self._vecs else None
        except ImportError:
            self._matrix = None
        if self.multi and self._matrix is not None:
            import numpy as np

            ex_texts, owners = [], []
            for i, r in enumerate(records):
                for ex in r.expansions:
                    ex_texts.append(ex)
                    owners.append(i)
            ex_keys = [_example_cache_key(model, t) for t in ex_texts]
            todo = list(dict.fromkeys((t, k) for t, k in zip(ex_texts, ex_keys, strict=True) if k not in cache))
            if todo:
                many = getattr(self.embedder, "embed_queries", None)
                # Example requests are queries, so they get the query side of the model.
                vecs = many([t for t, _ in todo]) if many else [self.embedder.embed_query(t) for t, _ in todo]
                for (_text, key), v in zip(todo, vecs, strict=True):
                    cache[key] = _norm(v)
                if self.cache_path:
                    _save_vectors(self.cache_path, cache)
            if ex_texts:
                self._ex_matrix = np.asarray([cache[key] for key in ex_keys], dtype="float32")
                self._ex_owner = np.asarray(owners)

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

            qv = np.asarray(q, dtype="float32")
            sims = self._matrix @ qv
            if self._ex_matrix is not None:
                ex = self._ex_matrix @ qv
                best = np.full(len(self._keys), -1.0, dtype="float32")
                np.maximum.at(best, self._ex_owner, ex)
                has = best > -1.0
                w = self.multi_weight
                sims = np.where(has, (1 - w) * sims + w * best, sims)
            n = min(limit, len(self._keys))
            idx = np.argpartition(-sims, n - 1)[:n] if n < len(self._keys) else np.arange(len(self._keys))
            scored = [(self._keys[i], float(sims[i])) for i in idx]
        else:
            scored = [(k, sum(a * b for a, b in zip(q, v))) for k, v in zip(self._keys, self._vecs)]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:limit]


AUTO_BACKEND = "auto"
_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    log.warning(message)


def fastembed_available() -> bool:
    """True when the optional ``dense`` extra (fastembed) is installed."""
    try:
        return importlib.util.find_spec("fastembed") is not None
    except (ImportError, ValueError):
        return False


def resolve_backend(
    configured: str | None = None,
    *,
    forced: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Which dense backend to use: ``fastembed`` or ``none``.

    An explicit CLI choice (``forced``) wins, then $QUIVER_DENSE_BACKEND, then ``configured``
    (``settings.dense.backend``). ``auto`` uses fastembed when it is installed and keyword
    search otherwise.
    """
    env = os.environ if env is None else env
    value = forced or env.get("QUIVER_DENSE_BACKEND") or configured
    backend = (value or "").strip().lower()
    if not backend or backend == AUTO_BACKEND:
        return "fastembed" if fastembed_available() else "none"
    return backend


def resolve_embedder(
    configured: str | None = None,
    model: str | None = None,
    cache_dir: str | None = None,
    *,
    forced: str | None = None,
    env: Mapping[str, str] | None = None,
) -> Embedder | None:
    """The embedder for the resolved dense backend, or None for keyword-only search.

    A forced/configured backend or model that cannot load (missing extra, unknown backend,
    bad model name, failed download) warns once and falls back to keyword search, never raises.
    """
    backend = resolve_backend(configured, forced=forced, env=env)
    if backend in ("none", ""):
        return None
    if backend != "fastembed":
        _warn_once(f"backend:{backend}", f"unknown dense backend {backend!r}; using BM25 only")
        return None
    chosen = model or default_model()
    try:
        return FastEmbedder(chosen, cache_dir=cache_dir)
    except ImportError:
        _warn_once(
            "fastembed-missing",
            "fastembed is not installed (pip install 'quiver-mcp[dense]'); using BM25 only",
        )
        return None
    except Exception as e:
        detail = " ".join(str(e).split()) or type(e).__name__
        _warn_once(f"model:{chosen}", f"could not load dense model {chosen!r}: {detail}; using BM25 only")
        return None
