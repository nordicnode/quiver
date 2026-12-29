"""First-run model downloads say what they fetch, how big it is, where it goes and how far along."""

import io
import time

from quiver.retrieval.download import announce_download, is_cached

CAT = [{"model": "org/tiny", "sources": {"hf": "Org/tiny-onnx"}, "model_file": "model.onnx", "size_in_GB": 0.001}]


def test_announces_model_size_cache_and_progress(tmp_path):
    out = io.StringIO()
    with announce_download("org/tiny", CAT, str(tmp_path), stream=out, every_s=0.05):
        d = tmp_path / "models--Org--tiny-onnx" / "blobs"
        d.mkdir(parents=True)
        (d / "x").write_bytes(b"0" * 500_000)
        time.sleep(0.2)
    text = out.getvalue()
    assert "org/tiny" in text and "about 1 MB" in text and str(tmp_path) in text
    assert "MB downloaded" in text and "50%" in text and "ready after" in text


def test_silent_when_cached(tmp_path):
    snap = tmp_path / "models--Org--tiny-onnx" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "model.onnx").write_bytes(b"x")
    assert is_cached(CAT[0], tmp_path)
    out = io.StringIO()
    with announce_download("org/tiny", CAT, str(tmp_path), stream=out):
        pass
    assert out.getvalue() == ""


def test_unknown_model_is_silent(tmp_path):
    out = io.StringIO()
    with announce_download("someone/else", CAT, str(tmp_path), stream=out):
        pass
    assert out.getvalue() == ""
