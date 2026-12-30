"""Size-aware default decision rule (docs/DECISION-RULE.md).

Applies to future default decisions only. The fusion, split and named_cap data already
looked at must not be re-decided under this rule.

Statistic, per outside set and k in {5, 10}: the paired per-request complete@k difference
in percentage points, variant minus main. Requests are paired by index (the harness keeps
the same request order across conditions, checked by the stored data hash).

Paired bootstrap: resample requests with replacement inside each set, same resampled
indices for both arms; B = 10,000 resamples; fixed root seed, per-test seeds derived from
sha256(root seed, set name, k), so the result never depends on iteration order.

Blocking conditions for condition ``cond`` against ``baseline``:

  (a) pooled: S = sum over outside sets of (diff@5 + diff@10), bootstrapped by resampling
      requests independently within each set (one resample per set shared by @5 and @10).
      Pass when the lower bound of its 95% percentile interval is strictly above 0.
  (b) no set drops: a set/k blocks when the upper bound of its paired bootstrap interval
      lies below -1.0 percentage points. The upper bound is at the 1 - alpha/M percentile
      (Bonferroni over M = 2 * number of sets tests, one-sided family-wise alpha = 0.05),
      so a single noisy small set cannot block and a large consistent drop still does.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

RESAMPLES = 10_000
ROOT_SEED = 20261230
ALPHA = 0.05
BLOCK_DROP_PP = 1.0
KS = ("5", "10")
_CHUNK = 2000


class RuleInputError(ValueError):
    pass


@dataclass
class SetVerdict:
    name: str
    n: int
    diff: dict[str, float] = field(default_factory=dict)
    lo95: dict[str, float] = field(default_factory=dict)
    hi95: dict[str, float] = field(default_factory=dict)
    hi_block: dict[str, float] = field(default_factory=dict)
    blocked: bool = False


def _rng(*parts: str) -> np.random.Generator:
    digest = hashlib.sha256(":".join((str(ROOT_SEED), *parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _bootstrap_mean(diffs: list[np.ndarray], n: int, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """100 * sum of per-request means over ``diffs``, resampling requests once per replicate."""
    out = np.empty(resamples)
    for start in range(0, resamples, _CHUNK):
        m = min(_CHUNK, resamples - start)
        idx = rng.integers(0, n, size=(m, n))
        out[start:start + m] = sum(d[idx].mean(axis=1) for d in diffs) * 100.0
    return out


def _set_diffs(data: dict, set_name: str, cond: str) -> tuple[int, dict[str, np.ndarray]]:
    base, var = data[set_name]["baseline"], data[set_name][cond]
    n = base.get("n")
    if not n or var.get("n") != n:
        raise RuleInputError(f"{set_name}: baseline and {cond} n differ or are missing")
    diffs: dict[str, np.ndarray] = {}
    for k in KS:
        bq, vq = base.get(f"q{k}"), var.get(f"q{k}")
        if not isinstance(bq, list) or not isinstance(vq, list):
            raise RuleInputError(f"{set_name}: missing per-request q{k} results for baseline or {cond}")
        if len(bq) != n or len(vq) != n:
            raise RuleInputError(f"{set_name}: q{k} length does not match n={n}")
        diffs[k] = np.asarray(vq, dtype=float) - np.asarray(bq, dtype=float)
    return n, diffs


def evaluate(data: dict, cond: str, *, resamples: int = RESAMPLES, alpha: float = ALPHA) -> dict:
    """Run the size-aware rule for ``cond`` against ``baseline``.

    Returns {"sets": [SetVerdict], "blocked": bool, "pooled_diff", "pooled_lo", "pooled_hi",
    "pooled_pass", "pass"}. Raises RuleInputError on missing or mismatched per-request data.
    """
    names = sorted(s for s in data if not s.startswith("_"))
    if not names:
        raise RuleInputError("no sets in data")
    m_tests = len(names) * len(KS)
    hi_pct = 100.0 * (1.0 - alpha / m_tests)
    verdicts: list[SetVerdict] = []
    pooled_boot = np.zeros(resamples)
    pooled_diff = 0.0
    for name in names:
        n, diffs = _set_diffs(data, name, cond)
        v = SetVerdict(name=name, n=n)
        for k in KS:
            boot = _bootstrap_mean([diffs[k]], n, resamples, _rng("set", name, k))
            v.diff[k] = round(float(diffs[k].mean() * 100.0), 3)
            v.lo95[k], v.hi95[k] = (round(float(x), 3) for x in np.percentile(boot, [2.5, 97.5]))
            v.hi_block[k] = round(float(np.percentile(boot, hi_pct)), 3)
            if v.hi_block[k] < -BLOCK_DROP_PP:
                v.blocked = True
            pooled_diff += 100.0 * float(diffs[k].mean())
        pooled_boot += _bootstrap_mean([diffs[k] for k in KS], n, resamples, _rng("pooled", name))
        verdicts.append(v)
    pooled_lo, pooled_hi = (round(float(x), 3) for x in np.percentile(pooled_boot, [2.5, 97.5]))
    pooled_pass = pooled_lo > 0.0
    blocked = any(v.blocked for v in verdicts)
    return {
        "sets": verdicts,
        "blocked": blocked,
        "blocked_sets": [v.name for v in verdicts if v.blocked],
        "pooled_diff": round(pooled_diff, 3),
        "pooled_lo": pooled_lo,
        "pooled_hi": pooled_hi,
        "pooled_pass": pooled_pass,
        "pass": pooled_pass and not blocked,
    }
