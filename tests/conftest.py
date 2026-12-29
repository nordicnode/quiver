"""Shared test fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _keyword_only_by_default(monkeypatch):
    """Keep tests deterministic without the optional dense extra unless a test asks for dense."""
    monkeypatch.setenv("QUIVER_DENSE_BACKEND", "none")
    from quiver.retrieval import dense

    monkeypatch.setattr(dense, "_WARNED", set())
