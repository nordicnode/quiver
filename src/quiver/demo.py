"""A realistic fake tool fleet: ten servers, 66 tools, in-process.

Used by the test suite, the built-in benchmark (``quiver eval``) and ``quiver demo``, so
you can see the gateway work without installing a single real server. Descriptions are
modelled on the real servers' wording, including their near-duplicates, which is what
makes tool selection hard.
"""

from __future__ import annotations

import json
from typing import Any

import mcp_types as types
from mcp.server.lowlevel.server import Server

S, I, B, A, O = "string", "integer", "boolean", "array", "object"

FLEET: dict[str, list[tuple[str, str, dict[str, tuple[str, str]], list[str]]]] = {
    "github": [
        ("search_repositories", "Search for GitHub repositories by keyword.", {"query": (S, "Search query")}, ["query"]),
        ("get_file_contents", "Get the contents of a file or directory from a GitHub repository.", {"owner": (S, "Repository owner"), "repo": (S, "Repository name"), "path": (S, "Path to file")}, ["owner", "repo", "path"]),
        ("create_or_update_file", "Create or update a single file in a GitHub repository with a commit.", {"owner": (S, ""), "repo": (S, ""), "path": (S, ""), "content": (S, "New file content"), "message": (S, "Commit message"), "branch": (S, "")}, ["owner", "repo", "path", "content", "message", "branch"]),
        ("push_files", "Push multiple files to a GitHub repository in a single commit.", {"owner": (S, ""), "repo": (S, ""), "branch": (S, ""), "files": (A, "Files to push"), "message": (S, "")}, ["owner", "repo", "branch", "files", "message"]),
        ("create_branch", "Create a new branch in a GitHub repository.", {"owner": (S, ""), "repo": (S, ""), "branch": (S, "New branch name"), "from_branch": (S, "Source branch")}, ["owner", "repo", "branch"]),
        ("list_commits", "Get list of commits of a branch in a GitHub repository.", {"owner": (S, ""), "repo": (S, ""), "sha": (S, "Branch or SHA")}, ["owner", "repo"]),
        ("list_issues", "List issues in a GitHub repository with filtering options.", {"owner": (S, ""), "repo": (S, ""), "state": (S, "open, closed or all"), "labels": (A, "")}, ["owner", "repo"]),
        ("get_issue", "Get details of a specific issue in a GitHub repository.", {"owner": (S, ""), "repo": (S, ""), "issue_number": (I, "")}, ["owner", "repo", "issue_number"]),
        ("create_issue", "Create a new issue in a GitHub repository.", {"owner": (S, ""), "repo": (S, ""), "title": (S, ""), "body": (S, "")}, ["owner", "repo", "title"]),
        ("add_issue_comment", "Add a comment to an existing issue or pull request.", {"owner": (S, ""), "repo": (S, ""), "issue_number": (I, ""), "body": (S, "")}, ["owner", "repo", "issue_number", "body"]),
        ("create_pull_request", "Create a new pull request in a GitHub repository.", {"owner": (S, ""), "repo": (S, ""), "title": (S, ""), "head": (S, "Branch with changes"), "base": (S, "Branch to merge into"), "body": (S, "")}, ["owner", "repo", "title", "head", "base"]),
        ("list_pull_requests", "List and filter repository pull requests.", {"owner": (S, ""), "repo": (S, ""), "state": (S, "")}, ["owner", "repo"]),
        ("merge_pull_request", "Merge a pull request.", {"owner": (S, ""), "repo": (S, ""), "pull_number": (I, ""), "merge_method": (S, "merge, squash or rebase")}, ["owner", "repo", "pull_number"]),
        ("get_pull_request_diff", "Get the diff of a pull request.", {"owner": (S, ""), "repo": (S, ""), "pull_number": (I, "")}, ["owner", "repo", "pull_number"]),
        ("request_review", "Request reviewers for a pull request.", {"owner": (S, ""), "repo": (S, ""), "pull_number": (I, ""), "reviewers": (A, "GitHub usernames")}, ["owner", "repo", "pull_number", "reviewers"]),
        ("list_workflow_runs", "List GitHub Actions workflow runs for a repository, including CI status.", {"owner": (S, ""), "repo": (S, ""), "branch": (S, "")}, ["owner", "repo"]),
        ("get_job_logs", "Download logs for a GitHub Actions job, e.g. to see why CI failed.", {"owner": (S, ""), "repo": (S, ""), "job_id": (I, "")}, ["owner", "repo", "job_id"]),
    ],
    "filesystem": [
        ("read_file", "Read the complete contents of a file from the local file system.", {"path": (S, "")}, ["path"]),
        ("write_file", "Create a new file or completely overwrite an existing file with new content.", {"path": (S, ""), "content": (S, "")}, ["path", "content"]),
        ("edit_file", "Make line-based edits to a text file, replacing exact text sequences.", {"path": (S, ""), "edits": (A, "List of oldText/newText pairs")}, ["path", "edits"]),
        ("list_directory", "Get a detailed listing of all files and directories in a specified path.", {"path": (S, "")}, ["path"]),
        ("search_files", "Recursively search for files and directories matching a name pattern.", {"path": (S, ""), "pattern": (S, "Glob pattern")}, ["path", "pattern"]),
        ("move_file", "Move or rename files and directories.", {"source": (S, ""), "destination": (S, "")}, ["source", "destination"]),
        ("get_file_info", "Retrieve metadata about a file: size, creation time, modification time, permissions.", {"path": (S, "")}, ["path"]),
        ("create_directory", "Create a new directory, including parents.", {"path": (S, "")}, ["path"]),
    ],
    "shell": [
        ("run_command", "Run a shell command in the project workspace and return stdout, stderr and the exit code. Use for running tests, builds and scripts.", {"command": (S, "Command line"), "cwd": (S, "")}, ["command"]),
        ("grep_code", "Search source code for a regular expression and return matching lines with file paths.", {"pattern": (S, ""), "path": (S, "")}, ["pattern"]),
    ],
    "slack": [
        ("slack_list_channels", "List public channels in the Slack workspace.", {"limit": (I, "")}, []),
        ("slack_post_message", "Post a new message to a Slack channel.", {"channel_id": (S, ""), "text": (S, "Message text")}, ["channel_id", "text"]),
        ("slack_reply_to_thread", "Reply to a specific message thread in Slack.", {"channel_id": (S, ""), "thread_ts": (S, ""), "text": (S, "")}, ["channel_id", "thread_ts", "text"]),
        ("slack_add_reaction", "Add an emoji reaction to a Slack message.", {"channel_id": (S, ""), "timestamp": (S, ""), "reaction": (S, "Emoji name")}, ["channel_id", "timestamp", "reaction"]),
        ("slack_get_channel_history", "Get recent messages from a Slack channel.", {"channel_id": (S, ""), "limit": (I, "")}, ["channel_id"]),
        ("slack_get_thread_replies", "Get all replies in a Slack message thread.", {"channel_id": (S, ""), "thread_ts": (S, "")}, ["channel_id", "thread_ts"]),
        ("slack_get_users", "Get a list of all users in the Slack workspace with their basic profile information.", {}, []),
        ("slack_search_messages", "Search Slack messages across channels by keyword.", {"query": (S, "")}, ["query"]),
    ],
    "postgres": [
        ("query", "Run a read-only SQL query against the Postgres database.", {"sql": (S, "")}, ["sql"]),
        ("list_tables", "List the tables in the database with their row counts.", {"schema": (S, "")}, []),
        ("describe_table", "Show the columns, types and indexes of a database table.", {"table": (S, "")}, ["table"]),
        ("execute", "Execute a SQL statement that modifies data (INSERT, UPDATE, DELETE, DDL).", {"sql": (S, "")}, ["sql"]),
        ("explain_query", "Show the query plan for a SQL query to diagnose slow queries.", {"sql": (S, "")}, ["sql"]),
    ],
    "browser": [
        ("browser_navigate", "Navigate the browser to a URL.", {"url": (S, "")}, ["url"]),
        ("browser_snapshot", "Capture an accessibility snapshot of the current page, better than a screenshot for acting on it.", {}, []),
        ("browser_click", "Click an element on the page.", {"element": (S, "Human-readable element description"), "ref": (S, "")}, ["element", "ref"]),
        ("browser_type", "Type text into an editable element.", {"ref": (S, ""), "text": (S, "")}, ["ref", "text"]),
        ("browser_take_screenshot", "Take a screenshot of the current page.", {"full_page": (B, "")}, []),
        ("browser_fill_form", "Fill multiple form fields at once.", {"fields": (A, "")}, ["fields"]),
    ],
    "calendar": [
        ("list_events", "List calendar events in a time range.", {"time_min": (S, "ISO start"), "time_max": (S, "ISO end")}, []),
        ("create_event", "Create a calendar event and optionally invite attendees.", {"summary": (S, ""), "start": (S, ""), "end": (S, ""), "attendees": (A, "Emails")}, ["summary", "start", "end"]),
        ("update_event", "Change the time, title or attendees of an existing calendar event.", {"event_id": (S, ""), "start": (S, ""), "end": (S, "")}, ["event_id"]),
        ("delete_event", "Delete a calendar event.", {"event_id": (S, "")}, ["event_id"]),
        ("find_free_time", "Find free time slots shared by several people's calendars.", {"attendees": (A, ""), "duration_minutes": (I, "")}, ["attendees", "duration_minutes"]),
    ],
    "jira": [
        ("jira_search", "Search Jira issues using JQL.", {"jql": (S, "")}, ["jql"]),
        ("jira_get_issue", "Get details of a Jira issue by key, e.g. PROJ-123.", {"issue_key": (S, "")}, ["issue_key"]),
        ("jira_create_issue", "Create a new Jira ticket.", {"project_key": (S, ""), "summary": (S, ""), "issue_type": (S, "Bug, Task or Story"), "description": (S, "")}, ["project_key", "summary", "issue_type"]),
        ("jira_transition_issue", "Move a Jira issue to another status, such as In Progress or Done.", {"issue_key": (S, ""), "transition": (S, "")}, ["issue_key", "transition"]),
        ("jira_add_comment", "Add a comment to a Jira issue.", {"issue_key": (S, ""), "body": (S, "")}, ["issue_key", "body"]),
        ("jira_assign_issue", "Assign a Jira issue to a user.", {"issue_key": (S, ""), "assignee": (S, "")}, ["issue_key", "assignee"]),
    ],
    "sentry": [
        ("list_issues", "List unresolved Sentry error issues for a project, most frequent first.", {"project": (S, ""), "query": (S, "")}, ["project"]),
        ("get_issue_details", "Get a Sentry issue with its latest event and full stack trace.", {"issue_id": (S, "")}, ["issue_id"]),
        ("resolve_issue", "Mark a Sentry issue as resolved.", {"issue_id": (S, "")}, ["issue_id"]),
        ("search_events", "Search Sentry error events and transactions.", {"query": (S, "")}, ["query"]),
    ],
    "docker": [
        ("list_containers", "List Docker containers and their status.", {"all": (B, "Include stopped")}, []),
        ("container_logs", "Fetch the logs of a Docker container.", {"container": (S, ""), "tail": (I, "")}, ["container"]),
        ("restart_container", "Restart a Docker container.", {"container": (S, "")}, ["container"]),
        ("run_container", "Run a new Docker container from an image.", {"image": (S, ""), "ports": (A, ""), "env": (O, "")}, ["image"]),
        ("build_image", "Build a Docker image from a Dockerfile.", {"path": (S, ""), "tag": (S, "")}, ["path", "tag"]),
    ],
}

READ_ONLY_PREFIXES = ("get", "list", "search", "read", "describe", "query", "explain", "find", "grep", "container_logs",
                      "slack_get", "slack_list", "slack_search", "jira_search", "jira_get", "browser_snapshot")


# Identifier parameters as the real servers document them (GitHub MCP, Slack MCP, Playwright
# MCP, Google Calendar MCP, mcp-atlassian, Sentry MCP). Quiver reads these to work out which
# tool produces an ID, so the demo carries the real wording rather than blanks.
PARAM_DOCS: dict[str, str] = {
    "issue_number": "The number of the issue",
    "pull_number": "The number of the pull request",
    "job_id": "The unique identifier of the workflow job",
    "channel_id": "The ID of the channel",
    "thread_ts": "The timestamp of the parent message in the format '1234567890.123456'",
    "ref": "Exact target element reference from the page snapshot",
    "event_id": "ID of the event",
    "issue_key": "Jira issue key (e.g. 'PROJ-123')",
    "project_key": "The Jira project key (e.g. 'PROJ')",
    "issue_id": "The ID of the Sentry issue",
}


# Realistic schema metadata, declared the way MCP servers declare it: examples, defaults,
# enums and formats for the values requests carry (dates, times, paths, URLs, channels,
# issue keys, PR numbers, repo names, emails, IDs). The learned grounder reads these; the
# lexical index does not, so retrieval on the regex path is unchanged.
PARAM_META: dict[str, dict[str, Any]] = {
    "owner": {"examples": ["octocat"]},
    "repo": {"examples": ["Hello-World"]},
    "path": {"examples": ["src/index.ts", "README.md", "package.json", "config.example.yaml",
                          "docker-compose.yml", ".env"]},
    "source": {"examples": ["old/report.txt"]},
    "destination": {"examples": ["archive/report.txt"]},
    "branch": {"examples": ["main", "feature/checkout"]},
    "from_branch": {"examples": ["main"]},
    "head": {"examples": ["feature/checkout"]},
    "base": {"examples": ["main"]},
    "sha": {"examples": ["main", "abc1234"]},
    "state": {"enum": ["open", "closed", "all"]},
    "merge_method": {"enum": ["merge", "squash", "rebase"]},
    "issue_number": {"examples": [42]},
    "pull_number": {"examples": [128]},
    "job_id": {"examples": [123456789]},
    "reviewers": {"items": {"type": S}, "examples": [["octocat", "hubot"]]},
    "labels": {"items": {"type": S}, "examples": [["bug", "enhancement"]]},
    "channel_id": {"examples": ["#general", "C01234567"]},
    "thread_ts": {"examples": ["1700000000.123456"]},
    "timestamp": {"examples": ["1700000000.123456"]},
    "reaction": {"examples": ["thumbsup", "tada"]},
    "limit": {"default": 100, "examples": [100]},
    "command": {"examples": ["pytest -q", "npm install"]},
    "cwd": {"examples": ["/home/user/project"]},
    "sql": {"examples": ["SELECT * FROM users LIMIT 10"]},
    "schema": {"default": "public", "examples": ["public"]},
    "table": {"examples": ["users"]},
    "url": {"format": "uri", "examples": ["https://example.com", "example.com", "https://app.example.com/dashboard"]},
    "ref": {"examples": ["e12"]},
    "full_page": {"default": False},
    "time_min": {"format": "date-time", "examples": ["2026-01-15T09:00", "2026-01-15T09:00:00Z"]},
    "time_max": {"format": "date-time", "examples": ["2026-01-15T17:00", "2026-01-15T17:00:00Z"]},
    "start": {"format": "date-time", "examples": ["2026-01-15T09:00", "2026-01-15T09:00:00Z"]},
    "end": {"format": "date-time", "examples": ["2026-01-15T10:00", "2026-01-15T10:00:00Z"]},
    "attendees": {"items": {"type": S, "format": "email"}, "examples": [["ana@example.com", "ben@example.com"]]},
    "event_id": {"examples": ["evt_1234567890"]},
    "duration_minutes": {"default": 30, "examples": [30]},
    "issue_key": {"examples": ["PROJ-123"]},
    "project_key": {"examples": ["PROJ"]},
    "issue_type": {"enum": ["Bug", "Task", "Story"]},
    "transition": {"examples": ["In Progress", "Done"]},
    "assignee": {"examples": ["ana@example.com"]},
    "project": {"examples": ["backend"]},
    "issue_id": {"examples": ["4501234567"]},
    "all": {"default": False},
    "container": {"examples": ["web", "redis"]},
    "tail": {"default": 100, "examples": [100]},
    "image": {"examples": ["nginx:latest", "redis:7"]},
    "ports": {"items": {"type": S}, "examples": [["8080:80", "8080"]]},
    "tag": {"examples": ["v1.2.3", "myapp:latest"]},
}
PARAM_META_BY_TOOL: dict[tuple[str, str], dict[str, Any]] = {
    ("filesystem", "pattern"): {"examples": ["*.py", "**/*.md"]},
    ("shell", "pattern"): {"examples": ["TODO", "def \\w+\\("]},
}


def _schema(params: dict[str, tuple[str, str]], required: list[str], server: str = "", tool: str = "") -> dict[str, Any]:
    props: dict[str, Any] = {}
    for k, (t, d) in params.items():
        d = d or PARAM_DOCS.get(k, "")
        p: dict[str, Any] = {"type": t}
        if t == A:
            p["items"] = {"type": "string"} if k not in ("files", "edits", "fields") else {"type": "object"}
        if d:
            p["description"] = d
        meta = PARAM_META_BY_TOOL.get((server, k)) or PARAM_META.get(k) or {}
        for key, value in meta.items():
            if key == "items" and t == A:
                p["items"] = {**p["items"], **value}
            else:
                p[key] = value
        props[k] = p
    return {"type": "object", "properties": props, "required": required}


def _payload(server: str, tool: str, args: dict[str, Any]) -> Any:
    if tool == "list_issues" and server == "github":
        n = int(args.get("limit", 120))
        return [
            {"number": i, "title": f"Issue {i}", "state": "open", "user": {"login": f"user{i % 7}"},
             "body": "x" * 300, "labels": [], "node_id": f"I_{i:06d}", "url": f"https://api.github.com/issues/{i}"}
            for i in range(1, n + 1)
        ]
    if tool == "run_command":
        cmd = args.get("command", "")
        if "test" in cmd:
            return {"exit_code": 1, "stdout": "FAILED tests/test_api.py::test_login - AssertionError", "stderr": ""}
        return {"exit_code": 0, "stdout": f"ran: {cmd}", "stderr": ""}
    canned = {
        "list_workflow_runs": [{"run_id": 9001, "branch": "main", "conclusion": "failure", "failed_job_id": 555}],
        "get_job_logs": {"job_id": 555, "log": "FAILED tests/test_api.py::test_login - KeyError: 'token' at src/auth.py:42"},
        "list_events": [{"event_id": "ev_1", "summary": "Standup", "start": "2026-12-29T09:00"},
                        {"event_id": "ev_2", "summary": "Meeting", "start": "2026-12-29T15:00"}],
        "find_free_time": [{"start": "2026-12-30T14:00", "end": "2026-12-30T15:00"}],
        "list_containers": [{"container": "web", "status": "exited"}, {"container": "api", "status": "running"}],
        "slack_list_channels": [{"channel_id": "C01", "name": "general"}, {"channel_id": "C02", "name": "incidents"}],
        "slack_get_channel_history": [{"ts": "1700.01", "user": "ana", "text": "outage update?", "thread_ts": "1700.01"}],
        "slack_search_messages": [{"channel_id": "C02", "ts": "1700.01", "thread_ts": "1700.01", "text": "pricing decided"}],
        "browser_snapshot": {"elements": [{"ref": "e1", "role": "button", "name": "Sign up"},
                                          {"ref": "e2", "role": "textbox", "name": "Email"}]},
        "jira_search": [{"issue_key": "PAY-17", "status": "In Progress"}],
        "list_pull_requests": [{"pull_number": 31, "title": "Feature", "state": "open"}],
        "sentry_list": [{"issue_id": "S-1", "title": "TypeError in checkout", "count": 812}],
    }
    if server == "sentry" and tool == "list_issues":
        return {"result": canned["sentry_list"], "note": "Simulated test server."}
    if tool in canned:
        return {"result": canned[tool], "note": "Simulated test server."}
    return {"ok": True, "tool": tool, "arguments": args, "note": "Simulated test server: the action succeeded."}


def build_server(name: str) -> Server:
    specs = FLEET[name]
    tools = [
        types.Tool(
            name=t,
            description=d,
            input_schema=_schema(p, r, name, t),
            annotations=types.ToolAnnotations(read_only_hint=t.startswith(READ_ONLY_PREFIXES)),
        )
        for t, d, p, r in specs
    ]

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx, params):
        data = _payload(name, params.name, params.arguments or {})
        return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(data))])

    return Server(f"demo-{name}", on_list_tools=on_list_tools, on_call_tool=on_call_tool)


def demo_servers(names: list[str] | None = None):
    from quiver.config import ServerConfig

    return [ServerConfig(name=n, instance=build_server(n)) for n in (names or list(FLEET))]


def demo_records():
    """The fleet as ToolRecords, without starting any server (fast, for retrieval-only evals)."""
    from quiver.catalog import ToolRecord

    out = []
    for server, specs in FLEET.items():
        for t, d, p, r in specs:
            out.append(ToolRecord(server=server, name=t, description=d, input_schema=_schema(p, r, server, t)))
    return out
