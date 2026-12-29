"""Say what is happening while a model is downloaded for the first time.

fastembed downloads a model on first use without telling the user anything; with a 430 MB
model that is minutes of silence that looks like a hang. :func:`announce_download` prints the
model, its size, where it is cached and, while it runs, how much has arrived (measured from the
cache directory itself, so it works whatever downloader fastembed uses). Nothing is printed
when the model is already cached.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def default_cache_dir() -> Path:
    """fastembed's own default when no cache_dir is given."""
    return Path(os.environ.get("FASTEMBED_CACHE_PATH") or Path(tempfile.gettempdir()) / "fastembed_cache")


def _describe(model: str, catalogue: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((m for m in catalogue if str(m.get("model", "")).lower() == model.lower()), None)


def is_cached(desc: dict[str, Any], cache: Path) -> bool:
    hf = ((desc.get("sources") or {}).get("hf") or "")
    if not hf:
        return False
    snaps = cache / f"models--{hf.replace('/', '--')}" / "snapshots"
    model_file = desc.get("model_file") or ""
    return snaps.is_dir() and any((s / model_file).exists() for s in snaps.iterdir())


def _size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


@contextmanager
def announce_download(model: str, catalogue: list[dict[str, Any]], cache_dir: str | None,
                      kind: str = "embedding model", stream=None, every_s: float = 5.0) -> Iterator[None]:
    stream = stream or sys.stderr
    desc = _describe(model, catalogue)
    cache = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    if desc is None or is_cached(desc, cache):
        yield
        return
    total = float(desc.get("size_in_GB") or 0) * 1e9
    size = f"about {total / 1e6:.0f} MB" if total else "size unknown"
    print(f"quiver: downloading the {kind} {model} ({size}) into {cache}; this happens once.",
          file=stream, flush=True)
    start, base = time.monotonic(), _size(cache) if cache.exists() else 0
    done = threading.Event()

    def report() -> None:
        while not done.wait(every_s):
            got = (_size(cache) if cache.exists() else 0) - base
            pct = f" ({min(99, 100 * got / total):.0f}%)" if total else ""
            print(f"quiver: {got / 1e6:.0f} MB downloaded{pct}, {time.monotonic() - start:.0f}s",
                  file=stream, flush=True)

    t = threading.Thread(target=report, daemon=True, name="quiver-download-progress")
    t.start()
    try:
        yield
    except BaseException:
        done.set()
        print(f"quiver: download of {model} failed", file=stream, flush=True)
        raise
    done.set()
    print(f"quiver: {model} ready after {time.monotonic() - start:.0f}s", file=stream, flush=True)
