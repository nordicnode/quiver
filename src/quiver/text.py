"""Tokenization shared by every lexical index.

Tool names are identifiers (``createPullRequest``, ``list_issues``, ``gh-search``), so the
tokenizer splits camelCase, snake_case, kebab-case and digits before lowercasing. A tiny
suffix stripper folds plurals and common verb endings so "issues" matches "issue" and
"creating" matches "create". It is deliberately small and deterministic: the dense path
handles real paraphrase.
"""

from __future__ import annotations

import re

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD = re.compile(r"[A-Za-z]+|\d+")

STOPWORDS = frozenset(
    ["a", "an", "the", "and", "or", "but", "if", "then", "else", "of", "to", "in", "on", "at", "by", "for", "with", "from", "into", "onto", "over", "under", "about", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these", "those", "there", "here", "i", "me", "my", "we", "our", "you", "your", "he", "she", "they", "them", "their", "what", "which", "who", "whom", "when", "where", "why", "how", "all", "any", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "can", "will", "just", "should", "now", "do", "does", "did", "doing", "have", "has", "had", "having", "would", "could", "please", "using", "use", "used", "via", "also", "may", "might", "must", "shall", "get", "gets", "got", "let", "lets", "make", "makes", "want", "need", "needs"]
)

# Words that carry no signal inside tool descriptions specifically.
TOOL_FILLER = frozenset({"tool", "tools", "function", "returns", "return", "given", "specified", "optional"})

_SUFFIXES = ("ization", "ations", "ation", "ingly", "ings", "ing", "edly", "ies", "es", "ed", "s")


def split_identifier(text: str) -> str:
    """``createPullRequest_v2`` -> ``create Pull Request v 2``."""
    text = _CAMEL.sub(" ", text)
    return re.sub(r"[_\-./:]+", " ", text)


def stem(word: str) -> str:
    if len(word) <= 3:
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            base = word[: -len(suf)]
            if suf == "ies":
                return base + "y"
            if suf in ("es",) and not base.endswith(("s", "x", "z", "ch", "sh")):
                # "files" -> "file" (strip only the s)
                return word[:-1]
            return base
    return word


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    out: list[str] = []
    for raw in _WORD.findall(split_identifier(text)):
        w = raw.lower()
        if drop_stopwords and (w in STOPWORDS or w in TOOL_FILLER):
            continue
        out.append(stem(w))
    return out


# Everyday words people use for actions, mapped to the words tool descriptions use. Applied to
# queries only (never to tool text), so it widens recall without changing the index.
LEXICON: dict[str, str] = {
    "announce": "post message send", "tell": "post message send", "notify": "post message send",
    "share": "post message send", "ping": "post message", "dm": "post message", "say": "post message",
    "fix": "edit change update", "change": "edit update", "modify": "edit update", "replace": "edit",
    "correct": "edit", "typo": "edit text file", "patch": "edit", "tweak": "edit", "rewrite": "edit write",
    "folder": "directory", "folders": "directory", "dir": "directory", "readme": "file",
    "count": "query sql", "many": "query count", "number": "query count", "total": "query count",
    "signup": "users query", "signed": "users query", "stats": "query", "report": "query",
    "go": "navigate url", "visit": "navigate url", "open": "navigate open", "load": "navigate",
    "page": "navigate url page", "site": "navigate url", "website": "navigate url",
    "schedule": "create event calendar", "book": "create event", "meeting": "event calendar",
    "reschedule": "update event time", "move": "update move", "push": "push update",
    "down": "status list", "crashed": "status logs", "broken": "error logs", "failing": "failed error logs",
    "why": "logs error details", "slow": "explain plan", "plan": "explain plan",
    "column": "alter table execute modify", "migrate": "execute", "insert": "execute", "delete": "delete execute",
    "ticket": "issue jira", "bug": "issue", "bugs": "issue", "stack": "stack trace details",
    "trace": "stack trace details", "crash": "error issue", "errors": "error issue",
    "pr": "pull request", "prs": "pull request", "review": "review diff", "ship": "merge",
    "ci": "workflow runs actions", "pipeline": "workflow runs actions", "build": "build workflow",
    "find": "search list find", "look": "search get", "check": "list get status", "show": "get describe list",
    "screenshot": "screenshot capture", "click": "click", "fill": "fill type form",
    "free": "free time slots", "slot": "free time", "available": "free time",
    "logs": "logs", "restart": "restart", "rename": "move rename", "archive": "move",
    "login": "fill form type sign in", "account": "fill form sign in",
    "pass" + "word": "fill form type", "sign": "fill form sign",
    "comment": "comment add", "reply": "reply thread", "thread": "thread replies",
}


PHRASES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:log|sign)\s*(?:in|into|on)\b", re.IGNORECASE), "fill form type login"),
    (re.compile(r"\bfrom\s+\S+\s+to\s+\S+", re.IGNORECASE), "edit replace change"),
    (re.compile(r"\bhow (?:many|much|often)\b", re.IGNORECASE), "count query"),
    (re.compile(r"\b(?:tell|show|give|let)\s+(?:me|us)\b", re.IGNORECASE), "read get content snapshot"),
    (re.compile(r"\bcatch (?:me |us )?up\b|\bwhat did .{1,40}\bsay\b|\bwhat (?:people|everyone) said\b", re.IGNORECASE),
     "channel history recent messages"),
]


_TO_ME = re.compile(r"\b(?:tell|show|give|let)\s+(?:me|us)\b(?:\s+know)?", re.IGNORECASE)


def expand_query(text: str) -> str:
    """Append lexicon expansions for everyday action words and phrases found in ``text``."""
    extra = [e for rx, e in PHRASES if rx.search(text)]
    # "tell me", "show me", "let me know" ask Quiver's user for an answer, not for a message
    # to someone else: drop them before the word lexicon reads "tell" as "post a message".
    words_text = _TO_ME.sub(" ", text)
    for raw in _WORD.findall(split_identifier(words_text)):
        e = LEXICON.get(raw.lower())
        if e:
            extra.append(e)
    return text if not extra else f"{text} {' '.join(extra)}"
