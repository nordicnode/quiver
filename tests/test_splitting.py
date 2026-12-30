from quiver.catalog import Catalog, ToolRecord
from quiver.planner import Planner, decompose
from quiver.retrieval.hybrid import HybridRetriever


def _catalog():
    recs = [
        ToolRecord("files", "read_file", "Read a file from disk."),
        ToolRecord("files", "write_file", "Write a file to disk."),
        ToolRecord("files", "list_directory", "List files in a directory."),
        ToolRecord("files", "search_files", "Search files by name pattern."),
        ToolRecord("files", "get_file_info", "Get metadata about a file."),
        ToolRecord("calendar", "create_event",
                   "Create a calendar event for a meeting room; include room details and attendees."),
        ToolRecord("calendar", "find_free_time", "Find free time in the calendar for a meeting."),
        ToolRecord("memory", "create_entity",
                   "Create an entity in the knowledge graph to remember a person's role, such as budget owner."),
        ToolRecord("memory", "search_entities", "Search the knowledge graph for remembered entities."),
    ]
    cat = Catalog()
    for r in recs:
        cat.add(r)
    retr = HybridRetriever()
    retr.build(recs)
    return cat, retr


def test_fragment_outside_step_top5_stays_its_own_step():
    cat, retr = _catalog()
    actions = Planner(cat, retr).actions()
    task = "Read the notes file and remember the budget owner"
    assert decompose(task, actions=actions) == ["Read the notes file, remember the budget owner"]
    assert decompose(task, actions=actions, retriever=retr) == [
        "Read the notes file", "remember the budget owner"
    ]


def test_detail_fragment_in_step_top5_merges():
    cat, retr = _catalog()
    actions = Planner(cat, retr).actions()
    task = "Create a calendar event for the meeting room, with the room details."
    assert decompose(task, actions=actions, retriever=retr) == [
        "Create a calendar event for the meeting room, with the room details"
    ]


def test_planner_uses_split_evidence_when_enabled(monkeypatch):
    cat, retr = _catalog()
    task = "Read the notes file and remember the budget owner"
    monkeypatch.setenv("QUIVER_SPLIT", "1")
    picks = Planner(cat, retr).plan(task, max_tools=6)
    assert any(r.startswith("step 2:") for p in picks for r in p.reasons)
    monkeypatch.setenv("QUIVER_SPLIT", "0")
    picks = Planner(cat, retr).plan(task, max_tools=6)
    assert not any(r.startswith("step 2:") for p in picks for r in p.reasons)
