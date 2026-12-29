"""The result budget holds for the whole result (bug audit #18)."""

from quiver.reducer import ReducePolicy, Reducer, ResultStore


def _total(red):
    return sum(len(c.get("text", "")) for c in red.content)


def test_many_small_text_blocks_respect_the_budget():
    store = ResultStore(None)
    r = Reducer(store, ReducePolicy(budget_chars=12_000))
    content = [{"type": "text", "text": f"{i:03d}" + "x" * 496} for i in range(200)]  # ~100k chars
    red = r.reduce("t", content)
    assert _total(red) <= 12_000 + 400  # the budget plus the handle note
    assert red.handle and store.get(red.handle).count("x" * 496) == 200  # nothing is lost
    assert "left out" in red.content[-1]["text"]


def test_blocks_share_fairly_and_small_ones_stay_whole():
    r = Reducer(ResultStore(None), ReducePolicy(budget_chars=3_000))
    content = [{"type": "text", "text": "short"}, {"type": "text", "text": "a" * 5_000},
               {"type": "text", "text": "b" * 5_000}]
    red = r.reduce("t", content)
    assert red.content[0]["text"] == "short"
    assert _total(red) <= 3_000 + 400
    assert "a" in red.content[1]["text"] and "b" in red.content[2]["text"]  # both cut, neither dropped


def test_results_within_budget_are_untouched():
    r = Reducer(ResultStore(None), ReducePolicy(budget_chars=3_000))
    content = [{"type": "text", "text": "x" * 900} for _ in range(3)]
    red = r.reduce("t", content)
    assert red.content == content and red.handle is None


def test_stored_results_are_private_and_expired_ones_go_at_startup(tmp_path):
    """#27: full results may hold secrets."""
    import os
    import time

    root = tmp_path / "results"
    store = ResultStore(root)
    h = store.put("token=abc")
    assert oct(root.stat().st_mode & 0o777) == "0o700"
    assert oct((root / f"{h}.txt").stat().st_mode & 0o777) == "0o600"
    assert store.get(h) == "token=abc"
    old = root / "r_0000000000.txt"
    old.write_text("stale")
    os.utime(old, (time.time() - 90_000, time.time() - 90_000))
    os.chmod(root, 0o755)
    ResultStore(root)  # startup
    assert not old.exists() and (root / f"{h}.txt").exists()
    assert oct(root.stat().st_mode & 0o777) == "0o700"
