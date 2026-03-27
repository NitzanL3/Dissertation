"""Statistical helpers for paired comparisons."""
from __future__ import annotations

from typing import Iterable, Tuple
import math
import numpy as np


def bootstrap_ci(
    diffs: Iterable[float],
    n_bootstrap: int = 5000,
    ci: float = 0.95,
    seed: int | None = None,
) -> Tuple[float, float, float]:
    data = np.array(list(diffs), dtype=float)
    if data.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    n = data.size
    samples = rng.choice(data, size=(n_bootstrap, n), replace=True)
    means = samples.mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(means, alpha))
    high = float(np.quantile(means, 1.0 - alpha))
    return float(np.mean(data)), low, high


def paired_t_test(diffs: Iterable[float]) -> float:
    data = np.array(list(diffs), dtype=float)
    n = data.size
    if n < 2:
        return 1.0
    mean = float(np.mean(data))
    std = float(np.std(data, ddof=1))
    if std == 0:
        return 1.0
    t = mean / (std / math.sqrt(n))
    try:
        from scipy import stats  # type: ignore

        return float(2.0 * (1.0 - stats.t.cdf(abs(t), df=n - 1)))
    except Exception:
        # Normal approximation fallback
        p = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t) / math.sqrt(2))))
        return float(max(min(p, 1.0), 0.0))


def wilcoxon_signed_rank(diffs: Iterable[float]) -> float:
    data = np.array(list(diffs), dtype=float)
    if data.size == 0:
        return 1.0
    try:
        from scipy import stats  # type: ignore

        return float(stats.wilcoxon(data).pvalue)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scipy is required for Wilcoxon signed-rank test") from exc
