"""Learned fusion weights for the planner (quiver/data/fusion.json, scripts/train_fusion.py)."""

import importlib.util
import json
import math
from pathlib import Path

from quiver import evals
from quiver.catalog import Catalog
from quiver.planner import Planner, decompose
from quiver.retrieval.hybrid import HybridRetriever


def _demo_planner(fusion: str | None = None):
    records = evals.demo_records_expanded(True)
    cat = Catalog()
    for r in records:
        cat.add(r)
    retr = HybridRetriever()
    retr.build(records)
    pl = Planner(cat, retr, None)
    if fusion is not None:
        pl.fusion = fusion
    return pl


def _train_fusion():
    path = Path(__file__).resolve().parents[1] / "scripts" / "train_fusion.py"
    spec = importlib.util.spec_from_file_location("train_fusion", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fusion_weights_file_has_bias_and_every_feature():
    path = Path(__file__).resolve().parents[1] / "src" / "quiver" / "data" / "fusion.json"
    data = json.loads(path.read_text())
    assert data["features"] == list(Planner.FEATURES)
    assert set(data["weights"]) == {"bias", *Planner.FEATURES}
    assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in data["weights"].values())
    pl = _demo_planner("learned")
    assert pl.fusion_weights() == data["weights"]


def test_learned_scores_are_the_sigmoid_of_the_feature_weights():
    pl = _demo_planner("learned")
    task = "Cancel tomorrow's standup."
    aff = pl.vocab().affinity(task)
    ents = pl.literals(task)
    _base, info = pl._candidates(task, aff, ents)
    feats = pl.features(task, info)
    w = pl.fusion_weights()
    ranked = pl._search(task, aff, ents, limit=15)
    assert ranked
    for key, score in ranked:
        z = w["bias"] + sum(w[name] * x for name, x in zip(pl.FEATURES, feats[key], strict=True))
        assert math.isclose(score, 1.0 / (1.0 + math.exp(-z)), rel_tol=1e-12, abs_tol=1e-12)
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)


def test_learned_fusion_runs_end_to_end_and_fixes_the_time_bonus_defect():
    pl = _demo_planner("learned")
    picks = pl.plan("Cancel tomorrow's standup.", max_tools=5)
    tools = [p.tool for p in picks]
    assert tools[0] == "calendar__delete_event"
    assert "calendar__list_events" in tools


def test_learned_app_affinity_does_not_outweigh_the_base_ranking():
    pl = _demo_planner("learned")
    w = pl.fusion_weights()
    assert 0.0 < w["app"] < min(w["rank"], w["lexical"])
    picks = pl.plan("search the codebase for TODO comments and open a GitHub issue listing them", max_tools=8)
    tools = [p.tool for p in picks]
    assert tools[0] == "shell__grep_code"
    assert sum(t.startswith("github__") for t in tools) < len(tools)


def test_learned_floor_fills_the_full_depth_while_rrf_keeps_its_floor():
    pl = _demo_planner("learned")
    assert pl.floor == 0.35
    picks = pl.plan("Run the test suite, read the file that fails, edit it, then post a summary in Slack.",
                    max_tools=8)
    assert len(picks) == 8


def test_learned_fusion_can_be_selected_by_environment(monkeypatch):
    monkeypatch.setenv("QUIVER_FUSION", "learned")
    assert _demo_planner().fusion == "learned"


def test_rrf_stays_the_default_fusion(monkeypatch):
    monkeypatch.delenv("QUIVER_FUSION", raising=False)
    assert _demo_planner().fusion == "rrf"


def test_training_script_extracts_feature_rows_and_labels():
    tf = _train_fusion()
    pl = tf.make_planner(evals.demo_records_expanded(True))
    task = "Cancel tomorrow's standup."
    needed = {"calendar__list_events", "calendar__delete_event"}
    rows = tf.request_rows(pl, task, needed)
    assert rows
    by_key = {}
    for key, feats, label in rows:
        assert set(feats) == set(Planner.FEATURES)
        assert all(0.0 <= v <= 1.0 for v in feats.values())
        assert label == int(key in needed)
        by_key[key] = (feats, label)
    assert by_key["calendar__delete_event"][1] == 1
    assert by_key["calendar__list_events"][1] == 1
    assert any(label == 0 for _, _, label in rows)
    aff = pl.vocab().affinity(task)
    _base, info = pl._candidates(task, aff, pl.literals(task))
    whole = pl.features(task, info)
    for key, values in whole.items():
        assert by_key[key][0] == dict(zip(Planner.FEATURES, values, strict=True))


def test_training_script_covers_each_step_and_the_whole_task():
    tf = _train_fusion()
    pl = tf.make_planner(evals.demo_records_expanded(True))
    task = "Run the test suite, read the file that fails, edit it, then post a summary in Slack."
    needed = {"shell__run_command", "filesystem__read_file", "filesystem__edit_file",
              "slack__slack_post_message"}
    rows = tf.request_rows(pl, task, needed)
    labelled = {k for k, _, label in rows if label}
    assert {"shell__run_command", "slack__slack_post_message"} <= labelled
    intents = decompose(task, actions=pl.actions())
    assert len(intents) > 1
    _base, info = pl._candidates(task, pl.vocab().affinity(task), pl.literals(task))
    whole = pl.features(task, info)
    assert len(rows) > len(whole)  # every step search contributes rows too
    candidates = set(whole)
    for intent in intents:
        _b, inf = pl._candidates(intent, pl.vocab().affinity(intent), pl.literals(intent))
        if inf is not None:
            candidates |= set(pl.features(intent, inf))
    assert {k for k, _, _ in rows} <= candidates
