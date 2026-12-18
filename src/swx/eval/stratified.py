"""Region bootstrap within strata, averaged across strata.

The development tests (partitions 2, 3 and 4) use models trained on different data, so their
scores are not on a common scale and pooling them into one metric would mix calibrations.
Instead each partition is scored separately, with its own region resampling, and the
partition scores are averaged with equal weight, like the mean of cross-validation folds.
Partitions contain disjoint regions, so resampling inside each one is the natural scheme.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from swx.eval.bootstrap import Metric, RegionResampler


class StratifiedResampler:
    def __init__(self, groups, strata, n_boot: int = 1000, seed: int = 0) -> None:
        groups = np.asarray(groups)
        strata = np.asarray(strata)
        if groups.shape != strata.shape:
            raise ValueError("groups and strata must have one entry per row")
        self.strata = sorted(set(strata.tolist()))
        self.masks = {s: strata == s for s in self.strata}
        seeds = np.random.SeedSequence(seed).generate_state(len(self.strata))
        self.resamplers = {
            s: RegionResampler(groups[self.masks[s]], n_boot=n_boot, seed=int(sd))
            for s, sd in zip(self.strata, seeds, strict=True)
        }
        self.n_boot = n_boot

    def _metric_for(self, metric: Metric | Mapping, stratum) -> Metric:
        return metric[stratum] if isinstance(metric, Mapping) else metric

    def estimate(self, y, p, metric: Metric | Mapping) -> tuple[float, dict]:
        """Equal-weight mean over strata of the metric on the full data, plus per-stratum values."""
        y, p = np.asarray(y), np.asarray(p)
        per = {}
        for s in self.strata:
            m = self.masks[s]
            per[s] = float(self._metric_for(metric, s)(y[m], p[m], np.ones(int(m.sum()))))
        return float(np.mean(list(per.values()))), per

    def replicates(self, y, p, metric: Metric | Mapping) -> tuple[np.ndarray, dict]:
        """Equal-weight mean over strata of each stratum's replicates, plus the per-stratum ones.

        A replicate in which any stratum is undefined (NaN) is NaN, so it drops out of intervals.
        """
        y, p = np.asarray(y), np.asarray(p)
        per = {}
        for s in self.strata:
            m = self.masks[s]
            per[s] = self.resamplers[s].replicates(y[m], p[m], self._metric_for(metric, s))
        macro = np.mean(np.stack([per[s] for s in self.strata]), axis=0)
        return macro, per
