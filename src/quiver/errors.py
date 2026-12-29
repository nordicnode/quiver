"""Errors a user can fix: the CLI prints them as one ``quiver: <message>`` line (exit code 2)
instead of a traceback. Anything else is a bug and keeps its traceback."""

from __future__ import annotations


class QuiverError(Exception):
    """An expected, user-fixable problem: bad config, unreadable state, a missing setting."""


class StateError(QuiverError, ValueError):
    """A state file under the data directory cannot be read or written."""
