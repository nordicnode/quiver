"""Learned literal grounding (quiver.grounding): values in a request -> the parameters that take them."""

from realfixture import real_catalog

from quiver.catalog import Catalog, ToolRecord
from quiver.demo import demo_records
from quiver.grounding import Grounder, quoted, shape, strip_literals
from quiver.planner import Planner
from quiver.retrieval.hybrid import HybridRetriever
from quiver.usage import UsageStore


def test_shapes():
    assert shape("facebook/react") == "a/a"
    assert shape("PROJ-42") == "A-99" and shape("PROJ-42", fine=False) == "A-9"
    assert shape("2024-01-15") == "9999-99-99"
    assert shape("Europe/London") == "Aa/Aa"


def test_quoted_values_but_not_apostrophes():
    assert quoted("GitHub repository in owner/repo format (e.g. \"facebook/react\").") == ["facebook/react"]
    assert quoted("defaults to the server's local timezone, 'Etc/UTC', when omitted") == ["Etc/UTC"]


def test_a_repo_literal_grounds_to_the_docs_server_not_to_file_paths():
    g = Grounder(real_catalog())
    sc = g.tool_scores("how does facebook/react handle hooks internally, check the docs")
    assert set(sc) == {"deepwiki__read_wiki_contents", "deepwiki__read_wiki_structure"}
    assert g.named_servers("how does facebook/react handle hooks internally") == {"deepwiki": 1}


def test_format_and_quoted_examples():
    g = Grounder(real_catalog())
    assert set(g.tool_scores("fetch https://example.com and summarise it")) == {"fetch__fetch"}
    assert "time__get_current_time" in g.tool_scores("what time is it in Europe/Paris")
    assert "git__git_log" in g.tool_scores("commits since 2024-01-15")


def test_plain_words_and_bare_numbers_rank_nothing():
    g = Grounder(real_catalog())
    assert g.tool_scores("add a new order for a widget totalling 200 to the database") == {}


def test_named_values_and_supplied_ids():
    cat = Catalog()
    for r in demo_records():
        cat.add(r)
    g = Grounder(cat)
    t = "Read yesterday's messages in the #incidents channel"
    hits = g.ground(t)
    assert "slack" in {g.params[i].server for _s, i, _v, _h in hits}
    assert g.supplied("slack__slack_get_channel_history", "channel_id", t, hits)
    assert set(g.tool_scores("Move Jira ticket PROJ-42 to In Progress")) <= {r.qualified for r in cat if r.server == "jira"}
    assert "docker__run_container" in g.tool_scores("run it on port 8080")


def test_plain_words_next_to_a_parameter_name_do_not_ground():
    cat = Catalog()
    for r in demo_records():
        cat.add(r)
    g = Grounder(cat)
    for t in ("List the files in the project root and read the package manifest.",
              "Find the README in the project folder and fix the typo in the install section."):
        assert not g.supplied("sentry__list_issues", "project", t)


def test_demo_schema_metadata_grounds_a_channel_and_a_port():
    cat = Catalog()
    for r in demo_records():
        cat.add(r)
    g = Grounder(cat)
    t = "Read yesterday's messages in the #incidents channel and reply in the thread about the outage."
    assert g.supplied("slack__slack_get_channel_history", "channel_id", t)
    assert g.named_servers("Find who is in the Slack workspace and DM the on-call engineer.") == {}
    assert "docker__run_container" in g.tool_scores("run it on port 8080")


def test_observed_argument_shapes_teach_a_parameter():
    rec = ToolRecord("shop", "get_order", "Get an order.", {"type": "object", "properties": {"ref": {"type": "string"}}})
    other = ToolRecord("crm", "find", "Find a customer.", {"type": "object", "properties": {"q": {"type": "string"}}})
    cat = Catalog()
    cat.add(rec)
    cat.add(other)
    assert Grounder(cat).tool_scores("where is ORD-2291-X") == {}
    usage = UsageStore()
    usage.record_call("s", "shop__get_order", True, arguments={"ref": "ORD-1188-Q"})
    assert usage.arg_shapes() == {("shop__get_order", "ref"): ["A-9999-A"]}  # the shape, never the value
    g = Grounder(cat, usage.arg_shapes())
    assert set(g.tool_scores("where is ORD-2291-X")) == {"shop__get_order"}


def test_words_inside_literals_are_not_app_mentions():
    assert strip_literals("edit docker-compose.yml and restart") == "edit and restart"


def test_planner_learned_mode_puts_the_grounded_tool_in():
    cat = real_catalog()
    retr = HybridRetriever()
    retr.build(list(cat))
    pl = Planner(cat, retr)
    pl.grounding = "learned"
    tools = [p.tool for p in pl.plan("how does facebook/react handle hooks internally, check the docs", 8)]
    assert {"deepwiki__read_wiki_contents", "deepwiki__read_wiki_structure"} <= set(tools[:4])
