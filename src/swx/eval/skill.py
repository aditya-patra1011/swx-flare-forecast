"""Forecast skill scores for rare-event classification, with optional row weights.

Row weights let the region bootstrap score a resample without copying any data: a row whose
region was drawn k times has weight k. Every function reduces to the plain score when all
weights are 1.

Contingency scores take binary forecasts (tp, fp, fn, tn). The Brier score and the reliability
table take probabilities. Scores that are undefined for the data at hand (no positives, no
negatives, empty denominator) return NaN instead of a misleading number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _weights(w: np.ndarray | None, n: int) -> np.ndarray:
    if w is None:
        return np.ones(n)
    w = np.asarray(w, dtype="float64")
    if w.shape != (n,):
        raise ValueError("weights must have one entry per row")
    if (w < 0).any():
        raise ValueError("weights must be non-negative")
    return w


def contingency(y, yhat, w=None) -> tuple[float, float, float, float]:
    """Weighted counts (tp, fp, fn, tn) of binary forecasts yhat against outcomes y."""
    y = np.asarray(y, dtype=bool)
    yhat = np.asarray(yhat, dtype=bool)
    if y.shape != yhat.shape:
        raise ValueError("y and yhat must have the same shape")
    w = _weights(w, len(y))
    tp = float(w[y & yhat].sum())
    fp = float(w[~y & yhat].sum())
    fn = float(w[y & ~yhat].sum())
    tn = float(w[~y & ~yhat].sum())
    return tp, fp, fn, tn


def tss_from_counts(tp: float, fp: float, fn: float, tn: float) -> float:
    """True Skill Statistic (Hanssen-Kuipers): hit rate minus false alarm rate."""
    pos, neg = tp + fn, fp + tn
    if pos <= 0 or neg <= 0:
        return float("nan")
    return tp / pos - fp / neg


def hss_from_counts(tp: float, fp: float, fn: float, tn: float) -> float:
    """Heidke Skill Score: accuracy relative to the accuracy expected by chance."""
    pos, neg = tp + fn, fp + tn
    denominator = pos * (fn + tn) + (tp + fp) * neg
    if pos <= 0 or neg <= 0 or denominator <= 0:
        return float("nan")
    return 2.0 * (tp * tn - fp * fn) / denominator


def tss_score(y, yhat, w=None) -> float:
    return tss_from_counts(*contingency(y, yhat, w))


def hss_score(y, yhat, w=None) -> float:
    return hss_from_counts(*contingency(y, yhat, w))


def _probabilities(p) -> np.ndarray:
    p = np.asarray(p, dtype="float64")
    if np.isnan(p).any():
        raise ValueError("probabilities must not contain NaN")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must lie in [0, 1]")
    return p


def brier_score(p, y, w=None) -> float:
    """Mean squared difference between forecast probability and the 0/1 outcome."""
    p = _probabilities(p)
    y = np.asarray(y, dtype="float64")
    w = _weights(w, len(y))
    total = w.sum()
    if total <= 0:
        return float("nan")
    return float((w * (p - y) ** 2).sum() / total)


def climatology(y, w=None) -> float:
    """Base rate: the forecast that always says the average frequency of the event."""
    y = np.asarray(y, dtype="float64")
    w = _weights(w, len(y))
    return float((w * y).sum() / w.sum()) if w.sum() > 0 else float("nan")


def brier_skill_score(p, y, ref, w=None) -> float:
    """1 - BS / BS_ref. `ref` is a probability (scalar) or one probability per row."""
    y = np.asarray(y, dtype="float64")
    ref_p = np.full(len(y), float(ref)) if np.ndim(ref) == 0 else np.asarray(ref, dtype="float64")
    reference = brier_score(ref_p, y, w)
    if not reference > 0:
        return float("nan")
    return 1.0 - brier_score(p, y, w) / reference


def reliability_table(p, y, edges) -> pd.DataFrame:
    """Forecast probability against observed frequency in bins [e0,e1), ..., [e_k-1, e_k]."""
    p = _probabilities(p)
    y = np.asarray(y, dtype="float64")
    edges = np.asarray(edges, dtype="float64")
    if len(edges) < 2 or (np.diff(edges) <= 0).any() or edges[0] > 0 or edges[-1] < 1:
        raise ValueError("edges must increase strictly and cover [0, 1]")
    which = np.digitize(p, edges[1:-1])
    rows = []
    for i in range(len(edges) - 1):
        in_bin = which == i
        n = int(in_bin.sum())
        rows.append(
            {
                "low": edges[i],
                "high": edges[i + 1],
                "n": n,
                "mean_forecast": float(p[in_bin].mean()) if n else float("nan"),
                "observed_freq": float(y[in_bin].mean()) if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def weighted_auc(score, y, w=None) -> float:
    """Probability that a positive outranks a negative (ties count half), with row weights.

    Rows with a NaN score or zero weight are ignored. NaN when one class is absent.
    """
    score = np.asarray(score, dtype="float64")
    y = np.asarray(y, dtype=bool)
    w = _weights(w, len(y))
    keep = ~np.isnan(score) & (w > 0)
    score, y, w = score[keep], y[keep], w[keep]
    w_pos = np.where(y, w, 0.0)
    w_neg = np.where(~y, w, 0.0)
    total_pos, total_neg = w_pos.sum(), w_neg.sum()
    if total_pos <= 0 or total_neg <= 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ordered = score[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(ordered)) + 1])
    pos = np.add.reduceat(w_pos[order], starts)
    neg = np.add.reduceat(w_neg[order], starts)
    negatives_below = np.cumsum(neg) - neg
    wins = (pos * negatives_below).sum() + 0.5 * (pos * neg).sum()
    return float(wins / (total_pos * total_neg))


def auc_metric(y, p, w):
    return weighted_auc(p, y, w)


def tss_at(threshold: float):
    """Metric for the bootstrap: TSS of the forecast 'score >= threshold'."""

    def metric(y, p, w):
        return tss_score(y, np.asarray(p, dtype="float64") >= threshold, w)

    return metric


def hss_at(threshold: float):
    """Metric for the bootstrap: HSS of the forecast 'score >= threshold'."""

    def metric(y, p, w):
        return hss_score(y, np.asarray(p, dtype="float64") >= threshold, w)

    return metric


def bss_against(ref):
    """Metric for the bootstrap: Brier skill of probabilities p against the reference ref."""

    def metric(y, p, w):
        return brier_skill_score(p, y, ref, w)

    return metric
