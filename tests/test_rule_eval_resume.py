"""Resume safety of the decision-rule harness: stored cells carry the harness commit and a
hash of the task data, and cells from a different harness or data are never reused."""

import asyncio
import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest


def _mod():
    path = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "rule_eval.py"
    spec = importlib.util.spec_from_file_location("rule_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cell_status_missing_ok_and_stale():
    m = _mod()
    assert m.cell_status({}, "demo-blind", "baseline", "abc123", "d1") == "missing"
    data = {"demo-blind": {"baseline": {"harness": "abc123", "data": "d1"}}}
    assert m.cell_status(data, "demo-blind", "baseline", "abc123", "d1") == "ok"
    assert m.cell_status(data, "demo-blind", "baseline", "def456", "d1") == "stale"
    assert m.cell_status(data, "demo-blind", "baseline", "abc123", "d2") == "stale"


def test_stale_cell_refused_without_force(tmp_path):
    m = _mod()
    out = tmp_path / "demo-keyword.json"
    out.write_text(json.dumps({"demo-blind": {"baseline": {"n": 25, "harness": "oldcommit", "data": "d"}}}))
    args = Namespace(label="t", sets="demo", conditions="baseline", dense="none", grouping="api",
                     only="blind", out=str(out), data_dir=str(tmp_path / "data"), force=False, data="")
    with pytest.raises(SystemExit) as e:
        asyncio.run(m.main_async(args))
    assert "Re-run with --force" in str(e.value)
