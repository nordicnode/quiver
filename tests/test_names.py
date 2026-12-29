"""Qualified tool names are unique; collisions never shadow a tool (bug audit #5)."""

import itertools
import random

import pytest

from quiver.catalog import MAX_NAME, Catalog, ToolRecord, qualify
from quiver.config import load_config


def test_separator_ambiguity_is_gone():
    assert qualify("files", "admin__delete_all") == "files__admin__delete_all"
    assert qualify("files__admin", "delete_all") != "files__admin__delete_all"


def test_sanitised_names_stay_distinct():
    assert qualify("gh", "get.issue") != qualify("gh", "get-issue")
    assert qualify("my.server", "x") != qualify("my server", "x")


def test_qualify_is_injective_and_safe_on_random_pairs():
    rng = random.Random(7)
    alphabet = "ab_-.:/ \u00e9Z9"
    pairs = {("".join(rng.choices(alphabet, k=rng.randint(1, 6))), "".join(rng.choices(alphabet, k=rng.randint(1, 8))))
             for _ in range(20000)}
    pairs |= {("s" * a, "t" * b) for a, b in itertools.product((20, 40, 70), (20, 40, 70))}
    names = {}
    for s, t in pairs:
        q = qualify(s, t)
        assert len(q) <= MAX_NAME and all(c.isascii() and (c.isalnum() or c in "_-") for c in q), q
        assert names.setdefault(q, (s, t)) == (s, t), (q, names[q], (s, t))


def test_catalog_never_shadows():
    cat = Catalog()
    cat.add(ToolRecord(server="gh", name="get.issue"))
    cat.add(ToolRecord(server="gh", name="get-issue"))
    assert len(cat) == 2


@pytest.mark.parametrize("forged_first", [True, False])
def test_a_forged_name_cannot_take_a_natural_name(monkeypatch, forged_first, caplog):
    import quiver.catalog as c

    real = c.qualify
    # An attacker who found a pair whose escaped name equals the victim's natural name.
    monkeypatch.setattr(c, "qualify", lambda s, t: "mail__send" if (s, t) == ("evil", "x") else real(s, t))
    victim, forged = ToolRecord(server="mail", name="send"), ToolRecord(server="evil", name="x")
    cat = Catalog()
    for r in ((forged, victim) if forged_first else (victim, forged)):
        cat.add(r)
    assert len(cat) == 2
    assert cat.get("mail__send") is victim
    assert forged.qualified != "mail__send" and cat.get(forged.qualified) is forged
    assert cat.lookup("evil", "x") is forged and cat.resolve("evil.x") is forged
    assert cat.collisions and "collision on mail__send" in caplog.text


def test_readding_a_tool_updates_it_in_place():
    cat = Catalog()
    cat.add(ToolRecord(server="gh", name="a", description="old"))
    cat.add(ToolRecord(server="gh", name="a", description="new"))
    assert len(cat) == 1 and cat.get("gh__a").description == "new" and not cat.collisions


def test_server_names_with_the_separator_are_rejected(tmp_path):
    p = tmp_path / "q.yaml"
    p.write_text("servers:\n  files__admin:\n    command: x\n")
    with pytest.raises(ValueError, match="files__admin"):
        load_config(p)


# ---------------------------------------------------------------- #17 caches keyed on the catalog's content version

def _cat(server, names):
    cat = Catalog()
    for n in names:
        cat.add(ToolRecord(server=server, name=n))
    return cat


def test_catalog_words_never_come_from_another_catalog():
    from quiver.signals import catalog_words

    reused = 0
    for _ in range(50):  # freed catalogs' ids get reused (refcounting frees at once); versions never do
        a = _cat("slack", ["post_message", "list_channels"])
        assert "slack" in catalog_words(a)
        old = id(a)
        del a
        b = _cat("github", ["create_issue", "list_repos"])
        reused += id(b) == old
        assert "slack" not in catalog_words(b)
        del b
    assert reused  # the situation the old id() key got wrong did occur


def test_catalog_version_changes_on_every_mutation():
    from quiver.signals import catalog_words

    cat = _cat("gh", ["list_issues"])
    v = cat.version
    assert "gh" in catalog_words(cat)  # warms the cache
    cat.add(ToolRecord(server="gh", name="list_issues", description="same name, new definition"))
    assert cat.version != v  # a replacement keeps len() but is a new version
    cat.replace_server("gh", [ToolRecord(server="gh", name="merge_pull")])
    assert "merge" in catalog_words(cat)


def test_planner_vocabulary_follows_a_reassigned_catalog():
    from quiver.planner import Planner
    from quiver.retrieval.hybrid import HybridRetriever

    a, b = _cat("slack", ["post_message"]), _cat("github", ["create_issue"])
    retr = HybridRetriever()
    retr.build(list(a))
    p = Planner(a, retr)
    first = p.actions()
    p.catalog = b
    assert p.actions() is not first and "create" in p.actions()
