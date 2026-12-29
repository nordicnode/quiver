"""Hybrid retrieval: lexical + dense, fused with Reciprocal Rank Fusion.

Each path returns up to ``depth`` candidates; a tool's fused score is the sum over paths
of ``1 / (k + rank)``. With k=20 and depth=120 this matches the configuration that held
~98% top-15 recall at ~1k tools in the SIGOPS ATC 2026 MCP Gateway paper. Exact-name hits
get a small bonus so "run the list_issues tool" always surfaces list_issues first.
"""

from __future__ import annotations

from quiver.catalog import ToolRecord
from quiver.retrieval.bm25 import BM25Index
from quiver.retrieval.dense import DenseIndex
from quiver.text import split_identifier


class HybridRetriever:
    def __init__(
        self, dense: DenseIndex | None = None, rrf_k: int = 20, depth: int = 120, reranker=None, rerank_depth: int = 25,
        sparse=None, doc_expander=None,
    ) -> None:
        import os

        meaning_path = dense is not None or sparse is not None
        default_lexicon = "none" if meaning_path else "hand"
        self.bm25 = BM25Index(lexicon_mode=os.environ.get("QUIVER_LEXICON", default_lexicon))
        self.bm25.doc_expander = doc_expander
        self.dense = dense
        self.sparse = sparse  # learned sparse index (quiver.retrieval.sparse), optional
        self.reranker = reranker
        self.rerank_depth = rerank_depth
        self.rerank_weight = 1.0
        self.rrf_k = rrf_k
        self.depth = depth
        self._names: dict[str, str] = {}

    @property
    def mode(self) -> str:
        m = "hybrid" if self.dense else "bm25"
        if self.sparse:
            m += "+sparse"
        return m + "+rerank" if self.reranker else m

    def build(self, records: list[ToolRecord]) -> None:
        self.bm25.build(records)
        if self.dense:
            self.dense.build(records)
        if self.sparse:
            self.sparse.build(records)
        if self.reranker:
            self.reranker.build(records)
        # Exact-name bonus only for names specific enough to mean the tool itself: two words
        # or more ("list issues"), never a lone common word ("search", "weather").
        self._names = {r.qualified: n for r in records
                       if len((n := split_identifier(r.name).lower()).split()) >= 2}

    def prime(self, queries: list[str]) -> None:
        if self.dense and hasattr(self.dense, "prime"):
            self.dense.prime(queries)

    def search(self, query: str, limit: int = 15) -> list[tuple[str, float]]:
        paths = [self.bm25.search(query, self.depth)]
        if self.dense:
            paths.append(self.dense.search(query, self.depth))
        if self.sparse:
            paths.append(self.sparse.search(query, self.depth))
        fused: dict[str, float] = {}
        for results in paths:
            for rank, (key, _score) in enumerate(results, start=1):
                fused[key] = fused.get(key, 0.0) + 1.0 / (self.rrf_k + rank)
        ql = " " + split_identifier(query).lower() + " "
        for key in fused:
            nm = self._names.get(key, "")
            if nm and f" {nm} " in ql:
                fused[key] += 1.0 / self.rrf_k
        out = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
        if self.reranker and out:
            head = [k for k, _ in out[: self.rerank_depth]]
            order = self.reranker.rerank(query, head)
            for rank, key in enumerate(order, start=1):
                fused[key] += self.rerank_weight / (self.rrf_k + rank)
            out = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
        return out[:limit]
