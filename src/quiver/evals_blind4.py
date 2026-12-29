"""Fourth blind set. Written 2026-12-29 10:25 PST, before v0.3.2 (goal-worded example
requests, app carry-over between steps, "tell me" handling), which came from agent-run misses
on blind set 3. Not looked at while tuning."""

BLIND4: list[tuple[str, list[str]]] = [
    ("Open the status page at status.example.com and tell me if anything is down.",
     ["browser__browser_navigate", "browser__browser_snapshot"]),
    ("Check what the signup page says about pricing.", ["browser__browser_navigate", "browser__browser_snapshot"]),
    ("Type 'hello' into the search box on the docs site and press the search button.",
     ["browser__browser_navigate", "browser__browser_type", "browser__browser_click"]),
    ("Show me the last 50 lines of the worker container's output.", ["docker__container_logs"]),
    ("Bounce the api container.", ["docker__restart_container"]),
    ("What's the average order value this month?", ["postgres__query"]),
    ("Rename the column email_addr to email in the users table.", ["postgres__execute"]),
    ("Which tables reference the accounts table? Describe accounts first.", ["postgres__describe_table"]),
    ("Free up an hour on Wednesday afternoon by pushing my 2pm to Thursday.",
     ["calendar__list_events", "calendar__update_event"]),
    ("Set up a lunch with Maya next Tuesday at noon.", ["calendar__create_event"]),
    ("Copy the contents of template.html into index.html.", ["filesystem__read_file", "filesystem__write_file"]),
    ("Is there a file called secrets.json anywhere in the repo folder?", ["filesystem__search_files"]),
    ("Who last touched the payments module? Show me recent commits.", ["github__list_commits"]),
    ("Open a PR from feature/login into main titled 'Login page'.", ["github__create_pull_request"]),
    ("Merge the approved PR 301.", ["github__merge_pull_request"]),
    ("Let #design know the new mockups are in Figma.", ["slack__slack_post_message"]),
    ("Find the message where Omar shared the API key rotation plan.", ["slack__slack_search_messages"]),
    ("Create a Jira story for dark mode and assign it to Ken.", ["jira__jira_create_issue", "jira__jira_assign_issue"]),
    ("What's the worst unresolved error in Sentry right now? Give me its stack trace.",
     ["sentry__list_issues", "sentry__get_issue_details"]),
    ("Grep the code for 'FIXME' and post the count in #eng.", ["shell__grep_code", "slack__slack_post_message"]),
]
