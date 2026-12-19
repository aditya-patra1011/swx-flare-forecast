"""Same-region AUC with a region bootstrap.

The same-region AUC counts only (event, non-event) pairs taken from the same active region: it
measures timing skill ("when does this region flare?") and ignores which regions flare.

Region bootstrap: a region drawn k times becomes k separate regions in the resample, so it
contributes k times its same-region wins and k times its same-region pairs, and pairs between
two copies of one region count as cross-region pairs. A replicate is therefore the ratio
    sum(k_r * wins_r) / sum(k_r * pairs_r)
and costs two dot products once the per-region wins and pairs are known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from swx.eval.metrics import rank_auc
from swx.eval.stratified import StratifiedResampler


def region_pair_stats(score, y, codes, n_regions: int) -> tuple[np.ndarray, np.ndarray]:
    """Same-region wins (ties count half) and pairs for every region index 0..n_regions-1.

    Rows with a missing score are ignored. Regions without both classes have zero pairs.
    """
    frame = pd.DataFrame(
        {
            "code": np.asarray(codes),
            "score": np.asarray(score, dtype="float64"),
            "y": np.asarray(y, dtype=bool),
        }
    )
    frame = frame[frame["score"].notna()]
    wins = np.zeros(n_regions)
    pairs = np.zeros(n_regions)
    for code, g in frame.groupby("code", sort=False):
        pos = int(g["y"].sum())
        neg = len(g) - pos
        if pos and neg:
            pairs[code] = pos * neg
            wins[code] = rank_auc(g["score"], g["y"]) * pos * neg
    return wins, pairs


def within_auc_from_draws(draws, wins, pairs) -> np.ndarray:
    """Same-region AUC of each resample; NaN when a resample holds no same-region pair."""
    draws = np.asarray(draws, dtype="float64")
    numerator = draws @ np.asarray(wins, dtype="float64")
    denominator = draws @ np.asarray(pairs, dtype="float64")
    safe = np.where(denominator > 0, denominator, 1.0)
    return np.where(denominator > 0, numerator / safe, np.nan)


def stratified_within_auc(strat: StratifiedResampler, y, score):
    """Equal-weight mean over strata of the same-region AUC, with its bootstrap replicates.

    Returns (estimate, per-stratum estimates, replicates, per-stratum replicates). The
    resampling is the one inside `strat`, so results are paired with any other metric computed
    from the same StratifiedResampler.
    """
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score, dtype="float64")
    per_estimate, per_reps = {}, {}
    for s in strat.strata:
        mask = strat.masks[s]
        resampler = strat.resamplers[s]
        wins, pairs = region_pair_stats(score[mask], y[mask], resampler.codes, resampler.n_groups)
        per_estimate[s] = float(wins.sum() / pairs.sum()) if pairs.sum() > 0 else float("nan")
        per_reps[s] = within_auc_from_draws(resampler.draws, wins, pairs)
    estimate = float(np.mean(list(per_estimate.values())))
    replicates = np.mean(np.stack([per_reps[s] for s in strat.strata]), axis=0)
    return estimate, per_estimate, replicates, per_reps
