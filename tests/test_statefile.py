"""Shared on-disk state under concurrent processes (E2E report 4.1): no crash, no lost entries,
private permissions."""

import json
import multiprocessing as mp
import os
import sys

import pytest

from quiver.catalog import ToolRecord
from quiver.errors import StateError
from quiver.expand import Expander
from quiver.proxy import CapabilityCache
from quiver.security import ApprovalStore, definition_fingerprint
from quiver.statefile import atomic_write, private_file, read_json, update_json

ROUNDS = 25
WORKERS = 6


def _approver(path, wid, rounds, start):
    start.wait()
    for i in range(rounds):
        store = ApprovalStore(path)  # a fresh process view each time, like a CLI run
        store.approve(ToolRecord("srv", f"w{wid}_t{i}", "d"), "first use")
        store.approve(ToolRecord("shared", "same", "one definition"), "first use")
        store.save()


def _capabilities(path, wid, rounds, start):
    start.wait()
    cache = CapabilityCache(path)
    for i in range(rounds):
        cache.put(f"https://u{wid}", f"m{i}", True, "test")


def _expander(path, wid, rounds, start):
    start.wait()

    class Stub(Expander):
        def _chat(self, prompt):
            import re

            return json.dumps({n: ["ex"] for n in re.findall(r'^- "([^"]+)"', prompt, re.MULTILINE)})

    ex = Stub(path, base_url="http://stub.invalid")
    ex.batch = 1
    ex.generate([ToolRecord(f"s{wid}", f"t{i}", "d") for i in range(rounds)])


def _hammer(target, path):
    ctx = mp.get_context("spawn" if sys.platform == "win32" else "fork")
    start = ctx.Event()
    procs = [ctx.Process(target=target, args=(path, w, ROUNDS, start)) for w in range(WORKERS)]
    for p in procs:
        p.start()
    start.set()
    for p in procs:
        p.join(60)
    assert [p.exitcode for p in procs] == [0] * WORKERS  # nobody crashed


def test_concurrent_processes_never_crash_or_lose_approvals(tmp_path):
    path = tmp_path / "approvals.json"
    _hammer(_approver, path)
    tools = json.loads(path.read_text())["tools"]
    assert len(tools["srv"]) == WORKERS * ROUNDS  # every process's approvals survived
    assert list(tools["shared"]) == ["same"]
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]  # no temp files left behind


def test_concurrent_capability_cache_writers_keep_every_entry(tmp_path):
    path = tmp_path / "upstreams.json"
    _hammer(_capabilities, path)
    assert len(json.loads(path.read_text())) == WORKERS * ROUNDS


def test_concurrent_expand_runs_keep_every_entry(tmp_path):
    path = tmp_path / "expansions.json"
    _hammer(_expander, path)
    assert len(json.loads(path.read_text())) == WORKERS * ROUNDS


def test_first_use_never_overwrites_a_different_first_definition(tmp_path):
    path = tmp_path / "approvals.json"
    a, b = ApprovalStore(path), ApprovalStore(path)  # two processes that both saw the tool as new
    ra, rb = ToolRecord("s", "t", "definition A"), ToolRecord("s", "t", "definition B")
    a.approve(ra, "first use")
    b.approve(rb, "first use")
    assert a.save() == []
    assert b.save() == ["s/t"]  # B lost the race: A's definition stands
    assert b.check(rb)[0] == "changed" and b.check(ra)[0] == "same"  # so B now holds its version
    # An explicit approval is a decision about that exact definition and replaces it.
    b.approve(rb, "user")
    assert b.save() == []
    assert ApprovalStore(path).get("s", "t")["fingerprint"] == definition_fingerprint(rb)


def test_reload_sees_other_processes_and_keeps_pending(tmp_path):
    path = tmp_path / "approvals.json"
    a, b = ApprovalStore(path), ApprovalStore(path)
    a.approve(ToolRecord("s", "x", "d"), "first use")
    a.save()
    b.approve(ToolRecord("s", "y", "d"), "first use")
    b.reload()
    assert b.get("s", "x") and b.get("s", "y")


def test_corrupt_approvals_are_refused_not_reset(tmp_path):
    path = tmp_path / "approvals.json"
    path.write_text("{not json")
    with pytest.raises(StateError, match="fix or delete"):
        ApprovalStore(path)
    assert path.read_text() == "{not json"


def test_helpers_write_private_files_and_dirs(tmp_path):
    d = tmp_path / "state"
    atomic_write(d / "a.json", "{}")
    update_json(d / "b.json", lambda cur: {**cur, "k": 1}, {})
    private_file(d / "c.sqlite")
    if sys.platform != "win32":
        assert oct(d.stat().st_mode & 0o777) == "0o700"
        for n in ("a.json", "b.json", "c.sqlite", "b.json.lock"):
            assert oct((d / n).stat().st_mode & 0o777) == "0o600", n
    assert read_json(d / "b.json") == {"k": 1}
    assert read_json(d / "missing.json", {}) == {}


def test_usage_database_is_private(tmp_path):
    from quiver.usage import UsageStore

    UsageStore(tmp_path / "data" / "usage.sqlite")
    if sys.platform != "win32":
        assert oct((tmp_path / "data").stat().st_mode & 0o777) == "0o700"
        assert oct((tmp_path / "data" / "usage.sqlite").stat().st_mode & 0o777) == "0o600"
