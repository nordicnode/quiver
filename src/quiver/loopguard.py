"""Loop guard: notice when a model is stuck and tell it so.

Small models get stuck re-running one lookup: the same call with the same arguments, or the
same search tool with ever-different guesses for something that isn't there. Both burn the
turn budget and end in a failed task. The guard appends one short note to the result the
first time each pattern shows up, then stays quiet for the rest of that streak.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _fp(obj: Any) -> str:
    return hashlib.blake2b(json.dumps(obj, sort_keys=True, default=str).encode(), digest_size=8).hexdigest()


class LoopGuard:
    def __init__(self, same_limit: int = 2, streak_limit: int = 4, window: int = 12) -> None:
        self.same_limit = same_limit
        self.streak_limit = streak_limit
        self.window = window
        self._recent: dict[str, list[tuple[str, str, str]]] = {}

    def reset(self, session: str) -> None:
        self._recent.pop(session, None)

    def check(self, session: str, tool: str, args: dict[str, Any], result: Any, loaded: list[str] | None = None) -> str | None:
        entry = (tool, _fp(args), _fp(result))
        hist = self._recent.setdefault(session, [])
        hist.append(entry)
        del hist[: -self.window]
        same = 0
        for e in reversed(hist):
            if e != entry:
                break
            same += 1
        streak = 0
        for e in reversed(hist):
            if e[0] != tool:
                break
            streak += 1
        others = [q for q in (loaded or []) if q != tool][-6:]
        alt = f" Tools already loaded that may fit: {', '.join(others)}." if others else ""
        if same == self.same_limit:
            return (f"[quiver: you called {tool} twice with the same arguments and got the same result. "
                    f"Repeating it won't change the answer. Use what it returned, try different arguments "
                    f"or another tool, or find tools for the next step.{alt}]")
        if streak == self.streak_limit and same < self.same_limit:
            return (f"[quiver: that's {tool} {self.streak_limit} times in a row. If what you're looking for "
                    f"isn't turning up, it may not exist: say so, or move on to the next step of the task.{alt}]")
        return None
