import json

from quiver.catalog import Catalog
from quiver.planner import Planner
from quiver.retrieval.hybrid import HybridRetriever
from quiver.usage import UsageStore
from quiver.usage_lane import Isotonic, RequestIndex, UsageLane

CITIES = ["paris", "tokyo", "lima", "oslo", "cairo", "quito", "perth", "dakar", "hanoi", "riga",
          "accra", "bern", "doha", "kyiv", "minsk"]


def _logs() -> list[tuple[str, list[str]]]:
    """Two habits that repeat, plus one-off requests whose tools never come back."""
    logs: list[tuple[str, list[str]]] = []
    for c in CITIES:
        logs.append((f"what is the weather forecast in {c}", ["weather__forecast"]))
        logs.append((f"email the quarterly report to {c} office", ["mail__send", "contacts__lookup"]))
    for i, word in enumerate(["llama", "violin", "glacier", "pepper", "orbit", "saddle", "lantern", "harbor"]):
        logs.append((f"tell me about the {word} collection number {i}", [f"oneoff__tool{i}"]))
    return logs


def test_request_index_similarity_is_self_normalised():
    idx = RequestIndex()
    idx.build(["weather forecast in paris", "send an email to bob", "weather forecast in tokyo"])
    hits = idx.similar("weather forecast in paris")
    assert hits[0] == (0, 1.0)
    assert 0 < hits[1][1] < 1.0
    assert idx.similar("compile the kernel module") == []
    assert all(d != 0 for d, _ in idx.similar("weather forecast in paris", skip=0))


def test_isotonic_is_monotone_and_smoothed():
    cal = Isotonic(prior=2.0).fit([0.1, 0.2, 0.3, 0.8, 0.9, 0.95], [0, 1, 0, 1, 1, 1])
    vals = [cal(x) for x in (0.0, 0.1, 0.25, 0.5, 0.9, 1.0)]
    assert vals == sorted(vals)
    assert 0 < vals[0] < vals[-1] < 1  # never certain, never zero


def test_lane_is_off_below_min_logs():
    lane = UsageLane(min_logs=20).fit(_logs()[:5])
    assert not lane.active
    assert lane.evidence("what is the weather forecast in paris") == {}


def test_lane_evidence_brings_the_whole_tool_set_and_ignores_novel_requests():
    lane = UsageLane().fit(_logs())
    ev = lane.evidence("please email the quarterly report to the lima office")
    assert ev["mail__send"] > 0.5 and ev["contacts__lookup"] > 0.5  # co-used tool comes along
    assert lane.evidence("rotate the database credentials") == {}
    # One-off requests are learned to be weak evidence, without any hand-set threshold.
    weak = lane.evidence("tell me about the trumpet collection")
    strong = lane.evidence("what is the weather forecast in lima")
    assert max(weak.values(), default=0) < strong["weather__forecast"]


def test_fuse_keeps_main_exactly_without_evidence_and_promotes_with_it():
    lane = UsageLane().fit(_logs())
    main = ["a", "b", "c", "d", "e"]
    lane.set_main_precision(5, [main] * 4, [{"a"}, {"a", "b"}, {"c"}, {"x"}])
    q = lane.main_precision(5)
    assert q == sorted(q, reverse=True)
    assert [t for t, *_ in lane.fuse(main, {}, 5)] == main
    # Weak evidence for a new tool: worth less than main's last pick, so nothing changes.
    assert [t for t, *_ in lane.fuse(main, {"z": q[-1] / 2}, 5)] == main
    # Strong evidence: it moves to the front and main's last pick drops off.
    assert [t for t, *_ in lane.fuse(main, {"z": 0.95}, 5)] == ["z", "a", "b", "c", "d"]
    # Evidence for a tool main already has lifts it.
    assert next(t for t, *_ in lane.fuse(main, {"d": 0.95}, 5)) == "d"
    # Tools that are not allowed (gone from the catalog, excluded) never enter.
    assert "z" not in [t for t, *_ in lane.fuse(main, {"z": 0.95}, 5, allowed=lambda t: t != "z")]


def test_usage_store_groups_logged_requests_and_imports_jsonl(tmp_path):
    u = UsageStore()
    u.record_query("s", "ship my branch")
    u.record_call("s", "github__push_files", True)
    u.record_call("s", "github__create_pull_request", True)
    assert u.logged_requests() == [("ship my branch", frozenset({"github__push_files",
                                                                 "github__create_pull_request"}))]
    f = tmp_path / "log.jsonl"
    f.write_text("\n".join(json.dumps({"query": q, "tools": t}) for q, t in _logs()) + "\n")
    assert u.import_jsonl(f) == sum(len(t) for _, t in _logs())
    assert len(u.logged_requests()) == len(_logs()) + 1
    assert u.log_size() == 2 + sum(len(t) for _, t in _logs())


def _demo_planner(usage: UsageStore, lane_on: bool) -> Planner:
    from quiver.demo import demo_records

    recs = demo_records()
    cat = Catalog()
    for r in recs:
        cat.add(r)
    retr = HybridRetriever()
    retr.build(recs)
    p = Planner(cat, retr, usage)
    p.use_lane = lane_on
    return p


def test_planner_lane_is_identity_for_new_requests_and_recalls_habits():
    u = UsageStore()
    habit = "do the friday close-out for finance"
    pairs = [(f"{habit} week {i}", ["postgres__query", "slack__slack_post_message"]) for i in range(15)]
    pairs += [(f"look up ticket {w}", ["github__list_issues"]) for w in CITIES[:10]]
    u.seed_requests(pairs)
    on, off = _demo_planner(u, True), _demo_planner(u, False)
    off.use_lane = False
    novel = "restart the crashed docker container and show its logs"
    assert [p.tool for p in on.plan(novel, 5)] == [p.tool for p in off.plan(novel, 5)]
    picks = on.plan(f"{habit} please", 5)
    tools = [p.tool for p in picks]
    assert "postgres__query" in tools and "slack__slack_post_message" in tools
    assert any("similar past requests" in r for p in picks for r in p.reasons)


def test_planner_without_logs_is_unchanged():
    on, off = _demo_planner(UsageStore(), True), _demo_planner(UsageStore(), False)
    for task in ("find the failing test, fix it, then open a PR", "post the weekly numbers to #finance"):
        assert [p.tool for p in on.plan(task, 8)] == [p.tool for p in off.plan(task, 8)]


def test_vote_feature_and_reserved_slots():
    lane = UsageLane(feature="vote", fusion="slots-1").fit(_logs())
    ev = lane.evidence("email the quarterly report to the oslo office")
    assert ev["mail__send"] > 0.5
    main = ["a", "b", "c"]
    assert [t for t, *_ in lane.fuse(main, {}, 3)] == main
    assert [t for t, *_ in lane.fuse(main, {"z": 0.01, "y": 0.02}, 3)] == ["y", "a", "b"]
