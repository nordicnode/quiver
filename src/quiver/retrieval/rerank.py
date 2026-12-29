"""Optional cross-encoder reranking of the top candidates.

A cross-encoder reads the request and each candidate tool together, which catches
relations an embedding misses ("cancel" -> delete_event). It only sees the top ``depth``
candidates, so cost stays flat as the catalog grows. Its ranking is fused with the
first-stage ranking rather than replacing it, so a weak reranker can't sink a strong hit.
"""

from __future__ import annotations

from quiver.catalog import ToolRecord
from quiver.retrieval.dense import doc_text

DEFAULT_RERANKER = "jinaai/jina-reranker-v1-turbo-en"


class CrossEncoderReranker:
    def __init__(self, model: str = DEFAULT_RERANKER, cache_dir: str | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        from quiver.retrieval.download import announce_download

        with announce_download(model, TextCrossEncoder.list_supported_models(), cache_dir, "reranker"):
            self._m = TextCrossEncoder(model_name=model, cache_dir=cache_dir)
        self.name = model
        self._docs: dict[str, str] = {}

    def build(self, records: list[ToolRecord]) -> None:
        self._docs = {r.qualified: doc_text(r) for r in records}

    def rerank(self, query: str, keys: list[str]) -> list[str]:
        keys = [k for k in keys if k in self._docs]
        if not keys:
            return []
        scores = list(self._m.rerank(query, [self._docs[k] for k in keys]))
        order = sorted(range(len(keys)), key=lambda i: -scores[i])
        return [keys[i] for i in order]
