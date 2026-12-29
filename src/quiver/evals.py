"""Built-in benchmark: multi-step tasks over the demo fleet.

Each task lists every tool it needs. We report, at a budget of k tools:

* **complete@k**: the share of tasks where *every* needed tool is in the loadout (the
  metric that predicts whether a multi-step agent run can finish);
* **recall@k**: the share of needed tools found, averaged over tasks.

The baseline is what most gateways ship: one lexical search over the task text, top-k.
Run ``quiver eval`` to reproduce. ToolRet support lives in ``scripts/toolret_eval.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

from quiver.catalog import Catalog
from quiver.demo import demo_records
from quiver.planner import Planner
from quiver.retrieval.bm25 import BM25Index
from quiver.retrieval.hybrid import HybridRetriever

TASKS: list[tuple[str, list[str]]] = [
    ("The CI on main is failing. Find out why from the job logs, fix the code, and open a pull request with the fix.",
     ["github__list_workflow_runs", "github__get_job_logs", "filesystem__edit_file", "github__create_pull_request"]),
    ("Run the test suite, read the file that fails, edit it, then post a summary in Slack.",
     ["shell__run_command", "filesystem__read_file", "filesystem__edit_file", "slack__slack_post_message"]),
    ("Look at the most frequent Sentry error, get its stack trace, and create a Jira bug for it.",
     ["sentry__list_issues", "sentry__get_issue_details", "jira__jira_create_issue"]),
    ("Find a 30 minute slot when Ana and Ben are both free and put a meeting on the calendar.",
     ["calendar__find_free_time", "calendar__create_event"]),
    ("Check which docker containers are down, read their logs and restart them.",
     ["docker__list_containers", "docker__container_logs", "docker__restart_container"]),
    ("Why is the orders query slow? Show the table structure and the query plan.",
     ["postgres__describe_table", "postgres__explain_query"]),
    ("Go to the signup page, fill in the form and take a screenshot of the result.",
     ["browser__browser_navigate", "browser__browser_fill_form", "browser__browser_take_screenshot"]),
    ("Create a branch, push the updated config files and open a pull request asking Dana to review.",
     ["github__create_branch", "github__push_files", "github__create_pull_request", "github__request_review"]),
    ("Read yesterday's messages in the #incidents channel and reply in the thread about the outage.",
     ["slack__slack_get_channel_history", "slack__slack_reply_to_thread"]),
    ("Move Jira ticket PROJ-42 to In Progress, assign it to me and leave a comment.",
     ["jira__jira_transition_issue", "jira__jira_assign_issue", "jira__jira_add_comment"]),
    ("Search the code for the deprecated login function and replace every call in those files.",
     ["shell__grep_code", "filesystem__edit_file"]),
    ("List open GitHub issues labelled bug and comment on each that we are looking into it.",
     ["github__list_issues", "github__add_issue_comment"]),
    ("Review pull request 87: read the diff and merge it with squash if it looks fine.",
     ["github__get_pull_request_diff", "github__merge_pull_request"]),
    ("Count how many users signed up last week from the database and post the number to Slack.",
     ["postgres__query", "slack__slack_post_message"]),
    ("Build the docker image for the api and run it on port 8080.",
     ["docker__build_image", "docker__run_container"]),
    ("Move my 3pm meeting tomorrow to 4pm.", ["calendar__list_events", "calendar__update_event"]),
    ("Find the README in the project folder and fix the typo in the install section.",
     ["filesystem__search_files", "filesystem__edit_file"]),
    ("Resolve the Sentry issue once the fix is merged, and close the matching Jira ticket as Done.",
     ["sentry__resolve_issue", "jira__jira_transition_issue"]),
    ("Find the most recent commits on the release branch and announce them in Slack.",
     ["github__list_commits", "slack__slack_post_message"]),
    ("Open the dashboard in the browser, click the export button and save a screenshot.",
     ["browser__browser_navigate", "browser__browser_click", "browser__browser_take_screenshot"]),
    ("Who in the Slack workspace has been talking about the billing migration? Search for it.",
     ["slack__slack_search_messages"]),
    ("Add a new column to the users table and verify the change by describing the table.",
     ["postgres__execute", "postgres__describe_table"]),
    ("Get the file src/app.py from the nordicnode/cheers repo on GitHub and update it with a commit.",
     ["github__get_file_contents", "github__create_or_update_file"]),
    ("Find all Jira bugs assigned to me that are still open and add a status comment to each.",
     ["jira__jira_search", "jira__jira_add_comment"]),
    ("Rename the old logs folder to archive and create a fresh logs directory.",
     ["filesystem__move_file", "filesystem__create_directory"]),
]


# Held out: written after the lexicon and planner were tuned on TASKS, and never tuned on.
# Report these numbers as the honest ones.
HELDOUT: list[tuple[str, list[str]]] = [
    ("Somebody broke the build. Pull the logs of the failed Actions job and tell the team in Slack what went wrong.",
     ["github__list_workflow_runs", "github__get_job_logs", "slack__slack_post_message"]),
    ("Grab the latest crash from Sentry with its stack trace and file a GitHub issue for it.",
     ["sentry__list_issues", "sentry__get_issue_details", "github__create_issue"]),
    ("Set up a one hour planning session with the design team next week.",
     ["calendar__find_free_time", "calendar__create_event"]),
    ("Cancel tomorrow's standup.", ["calendar__list_events", "calendar__delete_event"]),
    ("The web container keeps dying. Look at its logs and bring it back up.",
     ["docker__container_logs", "docker__restart_container"]),
    ("Which tables do we have, and what columns does the payments table have?",
     ["postgres__list_tables", "postgres__describe_table"]),
    ("Log in to the admin site with the test account and capture what the page shows.",
     ["browser__browser_navigate", "browser__browser_type", "browser__browser_snapshot"]),
    ("Write a new config file to disk and commit it to the repo on a new branch.",
     ["filesystem__write_file", "github__create_branch", "github__create_or_update_file"]),
    ("Catch me up on the replies in that Slack thread about the launch and react with a thumbs up.",
     ["slack__slack_get_thread_replies", "slack__slack_add_reaction"]),
    ("Open a Jira task for the onboarding docs and put it in progress.",
     ["jira__jira_create_issue", "jira__jira_transition_issue"]),
    ("Run the linter and the unit tests and show me the output.", ["shell__run_command"]),
    ("What did the last five commits on main change? Then open a PR from my feature branch.",
     ["github__list_commits", "github__create_pull_request"]),
    ("Delete the stale rows from the sessions table.", ["postgres__execute"]),
    ("Spin up a redis container exposing port 6379.", ["docker__run_container"]),
    ("How big is the uploads folder and when was it last modified?", ["filesystem__get_file_info"]),
    ("Find every TODO in the codebase.", ["shell__grep_code"]),
    ("Get the details of issue 512 on GitHub and reply to it with a workaround.",
     ["github__get_issue", "github__add_issue_comment"]),
    ("Find who is in the Slack workspace and DM the on-call engineer.",
     ["slack__slack_get_users", "slack__slack_post_message"]),
    ("Mark the Sentry error as fixed and post a note in the Jira ticket.",
     ["sentry__resolve_issue", "jira__jira_add_comment"]),
    ("List the files in the project root and read the package manifest.",
     ["filesystem__list_directory", "filesystem__read_file"]),
]


@dataclass
class Score:
    name: str
    complete: float
    recall: float
    mean_tools: float


def _score(name: str, loadouts: list[list[str]], k: int, tasks=None) -> Score:
    tasks = tasks or TASKS
    comp, rec = 0, 0.0
    for (_task, need), got in zip(tasks, loadouts):
        top = set(got[:k])
        hit = sum(1 for n in need if n in top)
        comp += hit == len(need)
        rec += hit / len(need)
    mean = sum(min(k, len(g)) for g in loadouts) / len(loadouts)
    return Score(name, comp / len(tasks), rec / len(tasks), mean)


def demo_records_expanded(expansions: bool):
    records = demo_records()
    if expansions:
        from pathlib import Path

        from quiver.expand import Expander

        Expander(Path(__file__).parent / "data" / "demo_expansions.json").apply(records)
    return records


def run(
    k: int = 8, retriever: HybridRetriever | None = None, tasks=None, signals: bool = True, expansions: bool = False
) -> list[Score]:
    tasks = tasks or TASKS
    records = demo_records_expanded(expansions)
    cat = Catalog()
    for r in records:
        cat.add(r)
    bm = BM25Index()
    bm.build(demo_records())
    base = [[key for key, _ in bm.search(t, k, expand=False)] for t, _ in tasks]
    retr = retriever or HybridRetriever()
    retr.build(records)
    single = [[key for key, _ in retr.search(t, k)] for t, _ in tasks]
    planner = Planner(cat, retr, None)
    planner.use_signals = signals
    planned = [[p.tool for p in planner.plan(t, max_tools=k)] for t, _ in tasks]
    return [
        _score("baseline: one BM25 search, top-k", base, k, tasks),
        _score(f"quiver retriever ({retr.mode}), one search", single, k, tasks),
        _score(f"quiver planner ({retr.mode}), whole-task loadout", planned, k, tasks),
    ]


def misses(
    k: int = 8, retriever: HybridRetriever | None = None, tasks=None, signals: bool = True, expansions: bool = False
) -> list[tuple[str, list[str]]]:
    tasks = tasks or TASKS
    records = demo_records_expanded(expansions)
    cat = Catalog()
    for r in records:
        cat.add(r)
    retr = retriever or HybridRetriever()
    retr.build(records)
    planner = Planner(cat, retr, None)
    planner.use_signals = signals
    out = []
    for t, need in tasks:
        got = {p.tool for p in planner.plan(t, max_tools=k)}
        missing = [n for n in need if n not in got]
        if missing:
            out.append((t, missing))
    return out
