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
    def __init__(self, dense: DenseIndex | None = None, rrf_k: int = 20, depth: int = 120) -> None:
        self.bm25 = BM25Index()
        self.dense = dense
        self.rrf_k = rrf_k
        self.depth = depth
        self._names: dict[str, str] = {}

    @property
    def mode(self) -> str:
        return "hybrid" if self.dense else "bm25"

    def build(self, records: list[ToolRecord]) -> None:
        self.bm25.build(records)
        if self.dense:
            self.dense.build(records)
        self._names = {r.qualified: split_identifier(r.name).lower() for r in records}

    def search(self, query: str, limit: int = 15) -> list[tuple[str, float]]:
        paths = [self.bm25.search(query, self.depth)]
        if self.dense:
            paths.append(self.dense.search(query, self.depth))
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
        return out[:limit]
