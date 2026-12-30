"""The size-aware decision rule (docs/DECISION-RULE.md) on synthetic data."""

import importlib.util
import sys
from pathlib import Path

import pytest


def _mod():
    path = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "size_aware.py"
    spec = importlib.util.spec_from_file_location("size_aware", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["size_aware"] = mod
    spec.loader.exec_module(mod)
    return mod


def _cell(q5: list[bool], q10: list[bool]) -> dict:
    return {"n": len(q5), "q5": q5, "q10": q10,
            "c5": round(100 * sum(q5) / len(q5), 2), "c10": round(100 * sum(q10) / len(q10), 2)}


def _make_set(n: int, base_ok: int, lost5: int = 0, lost10: int = 0, gained: int = 0) -> dict:
    b5 = [i < base_ok for i in range(n)]
    b10 = [i < base_ok for i in range(n)]
    v5, v10 = list(b5), list(b10)
    for i in range(lost5):
        v5[i] = False
    for i in range(lost10):
        v10[i] = False
    for j in range(gained):
        if base_ok + j < n:
            v5[base_ok + j] = True
            v10[base_ok + j] = True
    return {"baseline": _cell(b5, b10), "variant": _cell(v5, v10)}


def test_large_set_tiny_drop_does_not_block():
    m = _mod()
    # n=2000, 10 requests lost at each k: -0.5 pp, interval whole below 0 but not below -1.
    r = m.evaluate({"big": _make_set(2000, 1200, 10, 10)}, "variant")
    assert not r["blocked"]
    v = r["sets"][0]
    assert round(v.diff["5"], 1) == -0.5
    assert v.hi95["5"] < 0.0  # a real but tiny regression is detected as below zero...
    assert v.hi_block["5"] > -1.0  # ...yet not below the -1 point blocking margin
    assert not r["pooled_pass"]  # the pooled test is what blocks it instead


def test_small_set_tiny_drop_does_not_block():
    m = _mod()
    # n=14, 1 of 10 passing requests lost: -7.1 pp but far too noisy to block.
    r = m.evaluate({"small": _make_set(14, 10, 1, 1)}, "variant")
    assert not r["blocked"]
    assert r["sets"][0].hi_block["5"] > -1.0


def test_small_set_large_drop_blocks():
    m = _mod()
    # n=14, 8 of 14 passing requests lost: -57 pp, consistent enough to block.
    r = m.evaluate({"small": _make_set(14, 14, 8, 8)}, "variant")
    assert r["blocked"]
    assert r["blocked_sets"] == ["small"]
    assert r["sets"][0].hi_block["5"] < -1.0
    assert not r["pass"]


def test_pooled_improves_but_one_set_truly_worse_blocks():
    m = _mod()
    data = {**{f"win{i}": _make_set(300, 150, gained=30) for i in range(5)},
            "worse": _make_set(300, 200, 90, 90)}
    r = m.evaluate(data, "variant")
    assert r["pooled_pass"]
    assert r["pooled_lo"] > 0.0
    assert r["blocked"]
    assert r["blocked_sets"] == ["worse"]
    assert not r["pass"]


def test_exact_tie_does_not_block_and_pooled_does_not_pass():
    m = _mod()
    r = m.evaluate({"tie": _make_set(400, 300)}, "variant")
    assert not r["blocked"]
    v = r["sets"][0]
    assert (v.lo95["5"], v.hi95["5"]) == (0.0, 0.0)
    assert r["pooled_lo"] == 0.0
    assert not r["pooled_pass"]
    assert not r["pass"]


def test_zero_variance_full_regression_blocks():
    m = _mod()
    # Baseline all pass, variant all fail: every paired difference is -1, zero variance.
    r = m.evaluate({"allfail": _make_set(40, 40, 40, 40)}, "variant")
    assert r["blocked"]
    v = r["sets"][0]
    assert (v.lo95["5"], v.hi95["5"]) == (-100.0, -100.0)
    assert r["pooled_lo"] == -200.0


def test_pooled_needs_lower_bound_strictly_above_zero():
    m = _mod()
    r = m.evaluate({"tie": _make_set(400, 300), "gain": _make_set(400, 100, gained=20)}, "variant")
    assert not r["blocked"]
    assert r["pooled_lo"] > 0.0
    assert r["pass"]


def test_repeatable_with_fixed_seed():
    m = _mod()
    data = {"a": _make_set(150, 100, 5, 8, gained=3), "b": _make_set(60, 40, 2, 4)}
    assert m.evaluate(data, "variant") == m.evaluate(data, "variant")


def test_missing_or_mismatched_per_request_results_raise():
    m = _mod()
    data = {"s": _make_set(30, 20)}
    data["s"]["variant"]["q5"] = data["s"]["variant"]["q5"][:-1]
    with pytest.raises(m.RuleInputError):
        m.evaluate(data, "variant")
    data = {"s": _make_set(30, 20)}
    del data["s"]["baseline"]["q10"]
    with pytest.raises(m.RuleInputError):
        m.evaluate(data, "variant")
    with pytest.raises(m.RuleInputError):
        m.evaluate({}, "variant")
