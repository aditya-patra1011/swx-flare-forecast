"""Baseline models and the training-side protocol around them.

Only training data is used to fit a model and to choose its decision threshold: out-of-fold
predictions on the training set (folds are whole regions) pick the threshold that maximises
the True Skill Statistic, so no test label influences anything.

Feature sets are explicit lists. Flare-history counts (obs_n_*), prediction-window counts
(pred_n_*), labels and partition ids are never part of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from swx.features.magnetic import feature_names as magnetic_names
from swx.features.xray import FEATURE_COLS as XRAY_COLS

FEATURE_SETS: dict[str, list[str]] = {
    "xray": list(XRAY_COLS),
    "magnetic": list(magnetic_names()),
    "both": list(XRAY_COLS) + list(magnetic_names()),
}
KEY_COLS = ["harpnum", "start"]


def assemble_features(slices: pd.DataFrame, xray: pd.DataFrame, mag: pd.DataFrame) -> pd.DataFrame:
    """All model inputs as one float table, row-aligned with `slices`."""
    for name, frame in (("xray", xray), ("magnetic", mag)):
        if len(frame) != len(slices):
            raise ValueError(f"{name} features have {len(frame)} rows, slices have {len(slices)}")
        same = (frame["harpnum"].to_numpy() == slices["harpnum"].to_numpy()).all() and (
            frame["start"].to_numpy() == slices["start"].to_numpy()
        ).all()
        if not same:
            raise ValueError(f"{name} features are not aligned with the slices")
    table = pd.concat(
        [
            xray[XRAY_COLS].reset_index(drop=True),
            mag[list(magnetic_names())].reset_index(drop=True),
        ],
        axis=1,
    )
    return table[FEATURE_SETS["both"]].astype("float64")


def signed_log1p(x):
    """sign(x) * log(1 + |x|): tames values spanning many orders of magnitude, keeps NaN."""
    x = np.asarray(x, dtype="float64")
    return np.sign(x) * np.log1p(np.abs(x))


class Climatology:
    """Always forecasts the training base rate."""

    def fit(self, X, y):
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.rate_)
        return np.column_stack([1.0 - p, p])


def make_logistic(C: float = 0.1):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    return make_pipeline(
        FunctionTransformer(signed_log1p),
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=500),
    )


def make_lightgbm(n_jobs: int = 10, seed: int = 0):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.06,
        num_leaves=15,
        min_child_samples=300,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        max_bin=63,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )


MODELS = {"logreg": make_logistic, "lightgbm": make_lightgbm}


def grouped_folds(groups, y, n_splits: int = 4, seed: int = 0) -> np.ndarray:
    """Fold id per row; every group lies in exactly one fold, event regions spread evenly."""
    codes, uniques = pd.factorize(pd.Series(np.asarray(groups)))
    if len(uniques) < n_splits:
        raise ValueError("fewer groups than folds")
    has_event = np.zeros(len(uniques), dtype=bool)
    has_event[codes[np.asarray(y, dtype=bool)]] = True
    rng = np.random.default_rng(seed)
    fold_of_group = np.empty(len(uniques), dtype=int)
    offset = 0
    for flag in (True, False):
        members = rng.permutation(np.flatnonzero(has_event == flag))
        fold_of_group[members] = (np.arange(len(members)) + offset) % n_splits
        offset += len(members)
    return fold_of_group[codes]


def best_tss_threshold(y, p) -> tuple[float, float]:
    """Threshold t (forecast 'p >= t') with the highest TSS; ties go to the highest t."""
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype="float64")
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        raise ValueError("need both events and non-events to choose a threshold")
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    last = np.flatnonzero(np.append(np.diff(ps) != 0, True))  # last row of each distinct score
    tp = np.cumsum(ys)[last]
    fp = np.cumsum(~ys)[last]
    tss = tp / pos - fp / neg
    best = int(np.argmax(tss))
    return float(ps[last][best]), float(tss[best])


@dataclass(frozen=True)
class SplitResult:
    p_test: np.ndarray
    threshold: float
    oof_tss: float
    train_rate: float


def fit_predict_split(
    make_model, X_train, y_train, groups_train, X_test, n_splits: int = 4, seed: int = 0
) -> SplitResult:
    """Fit on the training rows, choose the TSS threshold out of fold, predict the test rows.

    The function never receives test labels. Training rows are folded by region.
    """
    X_train = np.asarray(X_train, dtype="float64")
    y_train = np.asarray(y_train, dtype=bool)
    folds = grouped_folds(groups_train, y_train, n_splits, seed)
    oof = np.empty(len(y_train))
    for k in range(n_splits):
        fit, held = folds != k, folds == k
        model = make_model()
        model.fit(X_train[fit], y_train[fit])
        oof[held] = model.predict_proba(X_train[held])[:, 1]
    threshold, oof_tss = best_tss_threshold(y_train, oof)
    final = make_model()
    final.fit(X_train, y_train)
    p_test = final.predict_proba(np.asarray(X_test, dtype="float64"))[:, 1]
    return SplitResult(p_test, threshold, oof_tss, float(y_train.mean()))
