"""No evidence never means no tools: the prior channel (quiver.prior)."""

from realfixture import real_catalog

from quiver.planner import Planner
from quiver.prior import FALLBACK_REASON, PriorChannel, evidence_share
from quiver.retrieval.hybrid import HybridRetriever
from quiver.usage import UsageStore


def _planner(usage=None):
    cat = real_catalog()
    retr = HybridRetriever()
    retr.build(list(cat))
    return Planner(cat, retr, usage), cat


def test_evidence_share_is_zero_without_known_words_and_one_with_only_known_words():
    pl, _ = _planner()
    assert evidence_share(pl.retriever.bm25, "what do you remember about Sam") == 0.0
    assert evidence_share(pl.retriever.bm25, "git status") == 1.0
    assert 0 < evidence_share(pl.retriever.bm25, "git status of zzqx") < 1
    assert evidence_share(pl.retriever.bm25, "what is it") == 0.0  # only stopwords


def test_a_request_no_tool_shares_a_word_with_still_gets_a_loadout():
    pl, cat = _planner()
    picks = pl.plan("what do you remember about Sam", max_tools=8)
    assert len(picks) == 8
    assert all(FALLBACK_REASON in p.reasons[0] for p in picks)
    # One per server first: every one of the 8 servers is shown.
    assert {cat.get(p.tool).server for p in picks} == set(cat.servers())


def test_the_fallback_is_silent_when_any_word_matches():
    pl, _ = _planner()
    picks = pl.plan("show the git status", max_tools=8)
    assert picks and not any(FALLBACK_REASON in r for p in picks for r in p.reasons)


def test_fallback_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("QUIVER_FALLBACK", "0")
    pl, _ = _planner()
    assert pl.plan("what do you remember about Sam", max_tools=8) == []


def test_usage_counts_order_the_prior_when_spelling_says_nothing():
    usage = UsageStore()
    for _ in range(5):
        usage.record_call("s", "memory__search_nodes", True)
    pl, _ = _planner(usage)
    picks = pl.plan("qqq zzz", max_tools=3)
    assert picks[0].tool == "memory__search_nodes"
    assert "most used" in picks[0].reasons[0]


def test_spelling_backs_off_for_a_typo():
    cat = real_catalog()
    prior = PriorChannel(cat)
    top = prior.rank("sequentail thinkng", 1)[0]
    assert top[0] == "thinking__sequentialthinking"


async def test_gateway_marks_a_fallback_loadout(tmp_path):
    from realfixture import real_records

    from quiver.config import Config, Settings
    from quiver.gateway import Gateway

    gw = Gateway(Config(settings=Settings(data_dir=tmp_path, warm_start=0)), usage=UsageStore())
    recs = real_records()
    gw.pool.all_tools = lambda: recs
    gw.rebuild()
    out = await gw.find("what do you remember about Sam", load=False, explain=True)
    assert out["tools"] and out["fallback"] is True and "best guess" in out["note"]
    out = await gw.find("show the git log", load=False)
    assert "fallback" not in out
