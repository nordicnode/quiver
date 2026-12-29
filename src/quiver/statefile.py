"""Quiver's on-disk state, written safely by any number of processes at once.

Every Quiver process (each MCP client's ``quiver serve``, ``quiver proxy``, a ``quiver
status`` run in a terminal) shares one data directory, so every state file it keeps
(tool approvals, the example-request cache, vector caches, the proxy's capability cache, the
catalog snapshot) is written the same way:

* **One writer at a time.** A writer holds an exclusive lock on ``<file>.lock`` (``flock``
  on POSIX, ``msvcrt.locking`` on Windows) for its whole read-merge-write.
* **Read, merge, write.** Under the lock the writer reads the file as it is on disk *now*
  and merges its own changes into it (each store says how), so a change another process
  made since this one loaded the file is kept, not overwritten by a stale snapshot.
* **Atomic replace.** The new contents go to a uniquely named temporary file in the same
  directory, are flushed and fsynced, then ``os.replace``-d over the file. A reader (which
  takes no lock) sees the old file or the new one, never a torn one, and two writers never
  share a temporary file.
* **Private.** Directories Quiver keeps state in are ``0700`` and every state file ``0600``:
  they hold tool definitions, logged requests and results.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from quiver.errors import StateError

DIR_MODE = 0o700
FILE_MODE = 0o600
LOCK_TIMEOUT_S = 30.0
_WINDOWS = sys.platform == "win32"


# ---------------------------------------------------------------- permissions

def private_dir(path: str | Path) -> Path:
    """Create ``path`` (and missing parents) and make the directory itself owner-only.

    Only the leaf is tightened: it is Quiver's own directory (``~/.quiver``, its ``results``
    folder, ``~/.cache/quiver``); a parent such as ``~/.cache`` is the user's business. A leaf
    left group/world-readable by an older Quiver is tightened too."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True, mode=DIR_MODE)
    if not _WINDOWS:
        st = p.stat()
        if st.st_mode & 0o077 and st.st_uid == os.getuid():
            os.chmod(p, DIR_MODE)
    return p


def private_file(path: str | Path) -> Path:
    """Make sure ``path`` exists as an owner-only file (created ``0600``, an older looser
    file tightened) in a private directory. For files another library opens itself, such as
    a SQLite database (SQLite gives its journal and WAL files the database's mode)."""
    p = Path(path)
    private_dir(p.parent)
    fd = os.open(p, os.O_RDWR | os.O_CREAT, FILE_MODE)
    os.close(fd)
    if not _WINDOWS and stat.S_IMODE(p.stat().st_mode) & 0o077:
        os.chmod(p, FILE_MODE)
    return p


# ---------------------------------------------------------------- locking

@contextlib.contextmanager
def locked(path: str | Path, timeout_s: float = LOCK_TIMEOUT_S) -> Iterator[None]:
    """Hold the inter-process write lock for the state file ``path`` (``<path>.lock``).

    Blocks until the lock is free. The lock is per open file, so two threads of one process
    exclude each other too."""
    p = Path(path)
    private_dir(p.parent)
    fd = os.open(p.with_name(p.name + ".lock"), os.O_RDWR | os.O_CREAT, FILE_MODE)
    try:
        _acquire(fd, timeout_s, p)
        try:
            yield
        finally:
            _release(fd)
    finally:
        os.close(fd)


if _WINDOWS:  # pragma: no cover - exercised on Windows only
    import msvcrt

    def _acquire(fd: int, timeout_s: float, p: Path) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.monotonic() > deadline:
                    raise StateError(f"timed out waiting for the lock on {p}") from None
                time.sleep(0.01)

    def _release(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _acquire(fd: int, timeout_s: float, p: Path) -> None:
        try:  # the common case: free, take it at once
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            pass
        deadline = time.monotonic() + timeout_s
        delay = 0.001
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise StateError(f"timed out waiting for the lock on {p}") from None
                time.sleep(delay)
                delay = min(delay * 2, 0.05)

    def _release(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


# ---------------------------------------------------------------- reading and writing

def atomic_write(path: str | Path, data: str | bytes) -> None:
    """Replace ``path`` with ``data`` atomically: unique temp file in the same directory,
    fsync, ``os.replace``. The file ends up ``0600``. Callers that merge take :func:`locked`
    around their read and this write; on its own this only guarantees no torn file."""
    p = Path(path)
    private_dir(p.parent)
    raw = data.encode("utf-8") if isinstance(data, str) else data
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")  # mode 0600
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    _fsync_dir(p.parent)


def _replace(src: str, dst: Path) -> None:
    # Windows refuses to replace a file another process has open for a moment (a reader).
    for attempt in range(50 if _WINDOWS else 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if not _WINDOWS or attempt == 49:
                raise
            time.sleep(0.02)


def _fsync_dir(d: Path) -> None:
    if _WINDOWS:
        return
    with contextlib.suppress(OSError):
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def read_json(path: str | Path, default: Any = None, strict: bool = False) -> Any:
    """The JSON in ``path``; ``default`` when there is no file. An unreadable or corrupt
    file is ``default`` too (a cache rebuilds), or a :class:`StateError` when ``strict``
    (state that must not be silently reset, such as tool approvals)."""
    p = Path(path)
    for attempt in range(20 if _WINDOWS else 1):
        try:
            text = p.read_text(encoding="utf-8")
            break
        except FileNotFoundError:
            return default
        except PermissionError:  # pragma: no cover - Windows, mid-replace
            if not _WINDOWS or attempt == 19:
                raise
            time.sleep(0.02)
        except OSError as e:
            if strict:
                raise StateError(f"cannot read {p}: {e}") from e
            return default
    try:
        return json.loads(text)
    except ValueError as e:
        if strict:
            raise StateError(f"cannot read {p}: {e}; fix or delete the file") from e
        return default


def update_json(path: str | Path, merge: Callable[[Any], Any], default: Any = None, strict: bool = False,
                indent: int | None = None) -> Any:
    """Read-merge-write ``path`` under its lock: ``merge(current_on_disk)`` returns the new
    contents, which are written atomically and returned. ``current_on_disk`` is ``default``
    when there is no file (or a corrupt one, unless ``strict``)."""
    with locked(path):
        current = read_json(path, default, strict=strict)
        new = merge(current)
        atomic_write(path, json.dumps(new, indent=indent, sort_keys=True, default=str))
        return new


def merge_keys(disk: Any, sets: dict[str, Any], deletes: set[str] | frozenset[str] = frozenset(),
               prefer: Callable[[Any, Any], Any] | None = None) -> dict[str, Any]:
    """The merge most caches want: the file's entries, plus this process's ``sets``, minus
    its ``deletes``. Entries only the file has are kept. When both have a key, ``prefer(disk,
    mine)`` picks (default: this process's value, the newer write)."""
    out = dict(disk) if isinstance(disk, dict) else {}
    for k in deletes:
        out.pop(k, None)
    for k, v in sets.items():
        out[k] = v if prefer is None or k not in out else prefer(out[k], v)
    return out
