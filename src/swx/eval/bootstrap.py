"""Bootstrap that resamples whole groups (active regions), never single slices.

Slices from one region overlap heavily: a single flare sits inside about 22 consecutive
prediction windows, and a region contributes hundreds of correlated slices. Treating slices as
independent makes confidence intervals far too narrow. Here every replicate draws as many
groups as the data contains, with replacement; a row simply gets the weight "number of times
its group was drawn", so a replicate costs one weighted metric evaluation and copies no data.

Use one RegionResampler for every model you compare on the same rows: the replicates are then
paired, and the difference of two models' replicates is the bootstrap distribution of their
difference.

Limit: regions that coexist share the same Sun-wide X-ray flux and flare clusters, so even
region-level intervals can be somewhat optimistic. Pass a coarser grouping (for example a
solar rotation) as `groups` to be more conservative.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

Metric = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


class RegionResampler:
    def __init__(self, groups, n_boot: int = 1000, seed: int = 0) -> None:
        series = pd.Series(np.asarray(groups))
        if series.isna().any():
            raise ValueError("groups must not contain missing values")
        if n_boot < 1:
            raise ValueError("n_boot must be at least 1")
        self.codes, uniques = pd.factorize(series)
        self.n_groups = len(uniques)
        self.n_boot = n_boot
        rng = np.random.default_rng(seed)
        probs = np.full(self.n_groups, 1.0 / self.n_groups)
        self.draws = rng.multinomial(self.n_groups, probs, size=n_boot)

    def replicates(self, y, p, metric: Metric) -> np.ndarray:
        """metric(y, p, w) evaluated on each resample; w is the row weight of that resample."""
        y = np.asarray(y)
        p = np.asarray(p)
        if len(y) != len(self.codes) or len(p) != len(self.codes):
            raise ValueError("y and p must have one entry per row of the grouping")
        out = np.empty(self.n_boot)
        for b in range(self.n_boot):
            weights = self.draws[b][self.codes].astype("float64")
            out[b] = metric(y, p, weights)
        return out


def percentile_ci(values, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the finite replicates; (NaN, NaN) when there are none."""
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    v = np.asarray(values, dtype="float64")
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(v, [tail, 100.0 - tail])
    return float(lo), float(hi)


def summarize(estimate: float, replicates, level: float = 0.95) -> dict[str, float]:
    reps = np.asarray(replicates, dtype="float64")
    lo, hi = percentile_ci(reps, level)
    return {
        "estimate": float(estimate),
        "lo": lo,
        "hi": hi,
        "width": hi - lo,
        "n_valid": int((~np.isnan(reps)).sum()),
        "n_boot": int(len(reps)),
    }


def bootstrap_metric(
    y, p, groups, metric: Metric, n_boot: int = 1000, seed: int = 0, level: float = 0.95
) -> dict[str, float]:
    """Point estimate on the full data plus a group-bootstrap interval."""
    resampler = RegionResampler(groups, n_boot=n_boot, seed=seed)
    estimate = metric(np.asarray(y), np.asarray(p), np.ones(len(y)))
    return summarize(estimate, resampler.replicates(y, p, metric), level)
