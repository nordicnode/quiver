"""Degenerate-output detection: is the model stuck repeating itself?

A model that falls into a loop emits the same stretch of text over and over until it hits
its output cap, which costs the whole cap and returns garbage. The detector watches the last
``window`` characters of generated text and measures how much of it is repetition: the share
of character n-grams in the window that already occurred earlier in the window,

    ratio = 1 - distinct n-grams / n-grams.

Ordinary prose and code reuse short phrases but rarely long ones, so with ``n`` = 32 their
ratio stays low; a loop with period p drives it towards 1 - p / window. It is
updated incrementally (one n-gram in, one out per character), so it costs O(1) per character
and needs no tokenizer, language model, regex or word list.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass


@dataclass
class RepetitionConfig:
    enabled: bool = True
    n: int = 32  # n-gram length in characters
    # Measured (STATUS.md, 2026-12-29): prose, code, Markdown and JSON from this repo peak at
    # 0.53 (pretty-printed JSON lists); loops of any period up to ~900 characters reach 0.85+.
    window: int = 6000  # characters looked at; a loop is caught if its period <= window * (1 - threshold)
    threshold: float = 0.85  # repetition ratio that counts as a loop
    min_chars: int = 1500  # never judge before this much text has been generated


class RepetitionDetector:
    def __init__(self, cfg: RepetitionConfig | None = None) -> None:
        self.cfg = cfg or RepetitionConfig()
        self._tail = ""  # the last n-1 characters, to form n-grams across feed() calls
        self._grams: deque[int] = deque()
        self._counts: Counter[int] = Counter()
        self.total_chars = 0
        self.ratio = 0.0
        self.tripped = False

    def feed(self, text: str) -> bool:
        """Add generated text; True once the output is degenerate."""
        if not self.cfg.enabled or not text or self.tripped:
            return self.tripped
        n, cap = self.cfg.n, max(1, self.cfg.window - self.cfg.n + 1)
        buf = self._tail + text  # the tail holds at most n-1 characters: every n-gram here is new
        for i in range(len(buf) - n + 1):
            g = hash(buf[i : i + n])
            self._grams.append(g)
            self._counts[g] += 1
            if len(self._grams) > cap:
                old = self._grams.popleft()
                self._counts[old] -= 1
                if not self._counts[old]:
                    del self._counts[old]
        self._tail = buf[-(n - 1):] if n > 1 else ""
        self.total_chars += len(text)
        if self._grams:
            self.ratio = 1 - len(self._counts) / len(self._grams)
        if self.total_chars >= self.cfg.min_chars and len(self._grams) >= min(cap, self.cfg.min_chars - n + 1):
            self.tripped = self.ratio >= self.cfg.threshold
        return self.tripped


def trim_loop(text: str, n: int = 32) -> str:
    """``text`` with a trailing loop cut down to a single copy of the repeated stretch."""
    if len(text) < 2 * n:
        return text
    probe = text[-n:]
    prev = text.rfind(probe, 0, len(text) - 1)
    if prev < 0:
        return text
    period = len(text) - n - prev
    if period <= 0:
        return text
    i = len(text) - period - 1
    while i >= 0 and text[i] == text[i + period]:
        i -= 1
    # text[i+1 :] repeats with this period; keep everything before it plus one period.
    return text[: i + 1 + period]
