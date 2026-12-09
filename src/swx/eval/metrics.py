"""Evaluation metrics."""

from __future__ import annotations

import pandas as pd


def rank_auc(score: pd.Series, y: pd.Series) -> float:
    """Probability that a random positive outranks a random negative (ties count half).

    Rows with a missing score are dropped. Returns NaN when one class is absent.
    """
    ok = score.notna().to_numpy()
    s = score[ok].reset_index(drop=True)
    t = y[ok].astype(bool).reset_index(drop=True)
    n_pos, n_neg = int(t.sum()), int((~t).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = s.rank(method="average")
    return float((ranks[t].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
