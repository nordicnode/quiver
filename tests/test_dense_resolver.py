"""One dense resolver shared by the gateway, the proxy and ``quiver eval``."""

import logging

from quiver import cli, evals
from quiver.catalog import ToolRecord
from quiver.cli import proxy_retriever_factory
from quiver.config import Config, Settings, load_config
from quiver.gateway import Gateway
from quiver.proxy import CachingEmbedder
from quiver.retrieval import dense
from quiver.retrieval.hybrid import HybridRetriever


class FakeEmbedder:
    name = "fake-model"

    def __init__(self, model, cache_dir=None):
        self.model = model
        self.cache_dir = cache_dir

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class CountingEmbedder:
    name = "fake-model"

    def __init__(self, counter):
        self.counter = counter

    def embed_documents(self, texts):
        self.counter.append(len(texts))
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def test_auto_picks_fastembed_only_when_installed(monkeypatch):
    monkeypatch.setattr(dense, "fastembed_available", lambda: False)
    assert dense.resolve_backend(env={}) == "none"
    assert dense.resolve_backend("auto", env={}) == "none"
    monkeypatch.setattr(dense, "fastembed_available", lambda: True)
    assert dense.resolve_backend(env={}) == "fastembed"
    assert dense.resolve_backend("auto", env={}) == "fastembed"


def test_config_flag_and_env_force_the_backend(monkeypatch):
    monkeypatch.setattr(dense, "fastembed_available", lambda: True)
    assert dense.resolve_backend("none", env={}) == "none"
    assert dense.resolve_backend("fastembed", env={}) == "fastembed"
    assert dense.resolve_backend("auto", env={}) == "fastembed"
    assert dense.resolve_backend("none", env={"QUIVER_DENSE_BACKEND": "fastembed"}) == "fastembed"
    assert dense.resolve_backend("fastembed", env={"QUIVER_DENSE_BACKEND": "none"}) == "none"
    assert dense.resolve_backend("none", env={"QUIVER_DENSE_BACKEND": "auto"}) == "fastembed"
    monkeypatch.setattr(dense, "fastembed_available", lambda: False)
    assert dense.resolve_backend("auto", env={}) == "none"
    assert dense.resolve_backend("none", env={"QUIVER_DENSE_BACKEND": "auto"}) == "none"
    assert dense.resolve_backend("none", env={"QUIVER_DENSE_BACKEND": "fastembed"}) == "fastembed"
    assert dense.resolve_backend(None, forced="fastembed", env={"QUIVER_DENSE_BACKEND": "none"}) == "fastembed"
    assert dense.resolve_backend("fastembed", forced="none", env={"QUIVER_DENSE_BACKEND": "fastembed"}) == "none"


def test_resolve_embedder_uses_configured_model_and_cache_dir(monkeypatch):
    seen = []

    def fake_fastembed(model, cache_dir=None):
        seen.append((model, cache_dir))
        return FakeEmbedder(model, cache_dir)

    monkeypatch.setattr(dense, "FastEmbedder", fake_fastembed)
    monkeypatch.setenv("QUIVER_DENSE_MODEL", "env/model")
    emb = dense.resolve_embedder("fastembed", None, "/tmp/models", env={})
    assert isinstance(emb, FakeEmbedder) and seen == [("env/model", "/tmp/models")]
    emb = dense.resolve_embedder("fastembed", "configured/model", "/tmp/models", env={})
    assert isinstance(emb, FakeEmbedder) and seen[-1] == ("configured/model", "/tmp/models")


def test_missing_extra_warns_once_and_falls_back(monkeypatch, caplog):
    def missing(model, cache_dir=None):
        raise ImportError("No module named 'fastembed'")

    monkeypatch.setattr(dense, "FastEmbedder", missing)
    with caplog.at_level(logging.WARNING):
        assert dense.resolve_embedder("fastembed", "m", env={}) is None
        assert dense.resolve_embedder("fastembed", "m", env={}) is None
    notices = [r.getMessage() for r in caplog.records if "fastembed" in r.getMessage()]
    assert len(notices) == 1 and "BM25" in notices[0] and "\n" not in notices[0]


def test_model_load_failure_warns_once_and_falls_back(monkeypatch, caplog):
    calls = []

    def broken(model, cache_dir=None):
        calls.append(model)
        raise OSError("bad model file\nline two")

    monkeypatch.setattr(dense, "FastEmbedder", broken)
    with caplog.at_level(logging.WARNING):
        assert dense.resolve_embedder("fastembed", "org/broken", env={}) is None
        assert dense.resolve_embedder("fastembed", "org/broken", env={}) is None
    notices = [r.getMessage() for r in caplog.records if "org/broken" in r.getMessage()]
    assert len(notices) == 1 and "BM25" in notices[0] and "\n" not in notices[0]
    assert calls == ["org/broken", "org/broken"]


def test_unknown_backend_warns_once_and_falls_back(caplog):
    with caplog.at_level(logging.WARNING):
        assert dense.resolve_embedder("fastembd", env={}) is None
        assert dense.resolve_embedder("fastembd", env={}) is None
    notices = [r.getMessage() for r in caplog.records if "dense backend" in r.getMessage()]
    assert len(notices) == 1 and "BM25" in notices[0]


def test_settings_default_dense_backend_is_none(tmp_path):
    assert Settings().dense_backend == "none"
    p = tmp_path / "q.yaml"
    p.write_text("settings: {}\n")
    cfg = load_config(p).settings
    assert cfg.dense_backend == "none" and cfg.dense_backend_explicit is False
    p.write_text("settings:\n  dense: { backend: auto }\n")
    cfg = load_config(p).settings
    assert cfg.dense_backend == "auto" and cfg.dense_backend_explicit is True
    p.write_text("settings:\n  dense: { backend: none }\n")
    cfg = load_config(p).settings
    assert cfg.dense_backend == "none" and cfg.dense_backend_explicit is True


def test_gateway_uses_resolver_and_vector_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(dense, "FastEmbedder", lambda model, cache_dir=None: FakeEmbedder(model, cache_dir))
    monkeypatch.delenv("QUIVER_DENSE_BACKEND")
    cfg = Config(settings=Settings(data_dir=tmp_path, warm_start=0, dense_backend="fastembed",
                                   dense_model="cfg/model"))
    gw = Gateway(cfg)
    assert gw.retriever.mode == "hybrid"
    emb = gw.retriever.dense.embedder
    assert isinstance(emb, FakeEmbedder) and emb.model == "cfg/model"
    assert emb.cache_dir == str(tmp_path / "models")
    assert gw.retriever.dense.cache_path == tmp_path / "vectors.json"

    # Restored default: keyword even with fastembed installed; explicit auto or env selects hybrid.
    monkeypatch.setattr(dense, "fastembed_available", lambda: True)
    gw = Gateway(Config(settings=Settings(data_dir=tmp_path, warm_start=0)))
    assert gw.retriever.mode == "bm25" and gw.retriever.dense is None
    gw = Gateway(Config(settings=Settings(data_dir=tmp_path, warm_start=0, dense_backend="auto")))
    assert gw.retriever.mode == "hybrid"
    monkeypatch.setenv("QUIVER_DENSE_BACKEND", "auto")
    gw = Gateway(Config(settings=Settings(data_dir=tmp_path, warm_start=0)))
    assert gw.retriever.mode == "hybrid"
    monkeypatch.setenv("QUIVER_DENSE_BACKEND", "none")
    gw = Gateway(Config(settings=Settings(data_dir=tmp_path, warm_start=0, dense_backend="fastembed")))
    assert gw.retriever.mode == "bm25"


def test_proxy_retriever_factory_uses_resolver(monkeypatch):
    monkeypatch.setattr(dense, "FastEmbedder", lambda model, cache_dir=None: FakeEmbedder(model, cache_dir))
    factory = proxy_retriever_factory(dense_model="proxy/model", forced="fastembed")
    retr = factory()
    assert retr.mode == "hybrid"
    assert isinstance(retr.dense.embedder, CachingEmbedder)
    assert retr.dense.embedder.name == "fake-model"
    assert proxy_retriever_factory(forced="none") is HybridRetriever
    assert proxy_retriever_factory("none") is HybridRetriever
    monkeypatch.delenv("QUIVER_DENSE_BACKEND")
    configured = proxy_retriever_factory("fastembed", "cfg/model")
    assert configured().dense is not None
    monkeypatch.setenv("QUIVER_DENSE_BACKEND", "none")
    assert proxy_retriever_factory("fastembed", "cfg/model") is HybridRetriever


def test_proxy_cli_passes_config_and_flag_to_the_resolver(tmp_path, monkeypatch):
    import uvicorn

    monkeypatch.setenv("QUIVER_HOME", str(tmp_path))
    monkeypatch.delenv("QUIVER_UPSTREAM", raising=False)
    monkeypatch.delenv("QUIVER_OPENAI_UPSTREAM", raising=False)
    monkeypatch.chdir(tmp_path)
    seen = []

    def fake_factory(*a, **k):
        seen.append((a, k))
        return HybridRetriever

    monkeypatch.setattr(cli, "proxy_retriever_factory", fake_factory)
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    base = ["proxy", "--openai-upstream", "https://api.example.com/v1", "--capability-cache", ""]
    cli.main(base)
    assert seen[-1] == (("fastembed", None), {})  # previous proxy default: model chosen -> fastembed
    cli.main([*base, "--dense", ""])
    assert seen[-1] == ((), {"forced": "none"})
    cli.main([*base, "--dense", "my/model"])
    assert seen[-1] == ((), {"dense_model": "my/model", "forced": "fastembed"})
    (tmp_path / "quiver.yaml").write_text("settings:\n  dense: { backend: auto, model: cfg/model }\n")
    cli.main(base)
    assert seen[-1] == (("auto", "cfg/model"), {})
    (tmp_path / "quiver.yaml").write_text("settings:\n  dense: { backend: none }\n")
    cli.main(base)
    assert seen[-1] == (("none", None), {})


def test_eval_uses_resolver_and_persistent_vector_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("QUIVER_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_resolve(configured=None, model=None, cache_dir=None, *, forced=None, env=None):
        calls.append({"configured": configured, "model": model, "cache_dir": cache_dir, "forced": forced})
        return CountingEmbedder(embeds)

    embeds = []
    monkeypatch.setattr(dense, "resolve_embedder", fake_resolve)
    records = [ToolRecord(server="s", name="t", description="do a thing", input_schema={})]
    seen = []

    def fake_run(k=8, retriever=None, tasks=None, signals=True, expansions=False):
        seen.append(retriever)
        retriever.build(records)
        return []

    monkeypatch.setattr(evals, "run", fake_run)
    cli.main(["eval", "--dense", "-k", "3"])
    assert calls[-1]["configured"] == "none"
    assert calls[-1]["forced"] == "fastembed"
    assert calls[-1]["cache_dir"] == str(tmp_path / "models")
    assert embeds == [1]
    assert (tmp_path / "vectors.json").exists()
    assert seen[0].dense.cache_path == tmp_path / "vectors.json"

    cli.main(["eval", "--dense", "-k", "3"])
    assert len(calls) == 2
    assert embeds == [1]


def test_eval_is_keyword_by_default_and_config_or_env_selects_dense(tmp_path, monkeypatch):
    monkeypatch.setenv("QUIVER_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QUIVER_DENSE_BACKEND")
    monkeypatch.setattr(dense, "fastembed_available", lambda: True)
    monkeypatch.setattr(dense, "FastEmbedder", lambda model, cache_dir=None: FakeEmbedder(model, cache_dir))
    seen = []

    def fake_run(k=8, retriever=None, tasks=None, signals=True, expansions=False):
        seen.append(retriever)
        return []

    monkeypatch.setattr(evals, "run", fake_run)
    cli.main(["eval"])
    assert seen[-1].mode == "bm25" and seen[-1].dense is None

    (tmp_path / "quiver.yaml").write_text("settings:\n  dense: { backend: auto }\n")
    cli.main(["eval"])
    assert seen[-1].mode == "hybrid"
    (tmp_path / "quiver.yaml").unlink()

    monkeypatch.setenv("QUIVER_DENSE_BACKEND", "auto")
    cli.main(["eval"])
    assert seen[-1].mode == "hybrid"


def test_eval_dense_load_failure_falls_back_with_one_warning(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("QUIVER_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def missing(model, cache_dir=None):
        raise ImportError("No module named 'fastembed'")

    monkeypatch.setattr(dense, "FastEmbedder", missing)
    seen = []

    def fake_run(k=8, retriever=None, tasks=None, signals=True, expansions=False):
        seen.append(retriever)
        return []

    monkeypatch.setattr(evals, "run", fake_run)
    with caplog.at_level(logging.WARNING):
        cli.main(["eval", "--dense"])
    assert seen[0].dense is None and seen[0].mode == "bm25"
    notices = [r.getMessage() for r in caplog.records if "fastembed" in r.getMessage()]
    assert len(notices) == 1 and "BM25" in notices[0]
