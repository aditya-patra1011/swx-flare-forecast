import numpy as np
import pandas as pd
import pytest

from swx.eval.metrics import rank_auc
from swx.features.magnetic import feature_names as magnetic_names
from swx.features.xray import FEATURE_COLS as XRAY_COLS
from swx.models.baselines import (
    FEATURE_SETS,
    Climatology,
    assemble_features,
    best_tss_threshold,
    fit_predict_split,
    grouped_folds,
    make_lightgbm,
    make_logistic,
    signed_log1p,
)


def signal_data(n=3000, n_groups=60, seed=0):
    """Eight features, two informative, some missing; the outcome is rare."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), n // n_groups)
    X = rng.normal(size=(n, 8))
    y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.7, n) > 1.6
    X[rng.random((n, 8)) < 0.05] = np.nan
    return X, y, groups


def test_feature_sets_are_explicit_and_contain_no_labels_or_flare_history():
    assert [len(FEATURE_SETS[k]) for k in ("xray", "magnetic", "both")] == [9, 122, 131]
    for names in FEATURE_SETS.values():
        assert len(set(names)) == len(names)
        for name in names:
            assert not name.startswith(("obs_n_", "pred_n_"))
            assert "FLARE" not in name
            assert name not in {"y", "label", "partition", "harpnum", "start", "obs_end"}
    assert set(FEATURE_SETS["both"]) == set(FEATURE_SETS["xray"]) | set(FEATURE_SETS["magnetic"])


def frames(n=5):
    slices = pd.DataFrame(
        {"harpnum": np.arange(n), "start": pd.date_range("2012-01-01", periods=n, freq="1h")}
    )
    xray = pd.concat(
        [slices, pd.DataFrame({c: 1.0 for c in XRAY_COLS}, index=slices.index)], axis=1
    )
    mag = pd.concat(
        [slices, pd.DataFrame({c: 2.0 for c in magnetic_names()}, index=slices.index)], axis=1
    )
    return slices, xray, mag


def test_assemble_features_returns_the_model_inputs_in_order():
    slices, xray, mag = frames()
    table = assemble_features(slices, xray, mag)
    assert list(table.columns) == FEATURE_SETS["both"]
    assert len(table) == len(slices)
    assert (table[XRAY_COLS] == 1.0).all().all()
    assert (table[list(magnetic_names())] == 2.0).all().all()


def test_assemble_features_rejects_misaligned_or_short_tables():
    slices, xray, mag = frames()
    shuffled = mag.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        assemble_features(slices, xray, shuffled)
    with pytest.raises(ValueError):
        assemble_features(slices, xray.iloc[:3], mag)


def test_signed_log1p():
    x = np.array([0.0, np.e - 1, -(np.e - 1), 1e22, np.nan])
    out = signed_log1p(x)
    assert out[:3] == pytest.approx([0.0, 1.0, -1.0])
    assert out[3] == pytest.approx(np.log1p(1e22))
    assert np.isnan(out[4])


def test_climatology_forecasts_the_training_rate():
    model = Climatology().fit(np.zeros((10, 3)), np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
    proba = model.predict_proba(np.zeros((4, 3)))
    assert proba.shape == (4, 2)
    assert proba[:, 1] == pytest.approx(0.1)
    assert proba.sum(axis=1) == pytest.approx(1.0)


def test_grouped_folds_keep_each_group_in_one_fold_and_spread_events():
    groups = np.repeat(np.arange(40), 5)
    y = np.isin(groups, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) & (np.arange(200) % 5 == 0)
    folds = grouped_folds(groups, y, n_splits=4, seed=1)
    for g in range(40):
        assert len(set(folds[groups == g])) == 1
    event_groups = np.unique(groups[y])
    per_fold = np.bincount([folds[groups == g][0] for g in event_groups], minlength=4)
    assert per_fold.max() - per_fold.min() <= 1
    assert per_fold.sum() == 10
    assert np.array_equal(folds, grouped_folds(groups, y, n_splits=4, seed=1))
    assert not np.array_equal(folds, grouped_folds(groups, y, n_splits=4, seed=2))


def test_grouped_folds_needs_enough_groups():
    with pytest.raises(ValueError):
        grouped_folds(np.array([1, 1, 2]), np.array([0, 1, 0]), n_splits=4)


def test_best_tss_threshold_hand_computed():
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    y = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    # 3 events, 5 non-events. Forecast "p >= t": t=0.9: 1/3; 0.8: 2/3; 0.7: 2/3-1/5;
    # 0.6: 1-1/5 = 0.8 (best); 0.5: 1-2/5; ...
    threshold, tss = best_tss_threshold(y, p)
    assert threshold == 0.6
    assert tss == pytest.approx(0.8)


def test_best_tss_threshold_handles_ties_and_prefers_the_higher_threshold():
    p = np.array([0.8, 0.8, 0.8, 0.8, 0.2, 0.2])
    y = np.array([1, 0, 1, 0, 0, 0])
    # t=0.8: tp 2/2 - fp 2/4 = 0.5; t=0.2: 1 - 1 = 0
    assert best_tss_threshold(y, p) == (0.8, pytest.approx(0.5))
    flat = best_tss_threshold(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5]))
    assert flat == (0.5, 0.0)


def test_best_tss_threshold_needs_both_classes():
    with pytest.raises(ValueError):
        best_tss_threshold(np.zeros(4), np.arange(4))
    with pytest.raises(ValueError):
        best_tss_threshold(np.ones(4), np.arange(4))


def test_logistic_pipeline_learns_a_signal_with_missing_values():
    X, y, _ = signal_data()
    model = make_logistic().fit(X[:2000], y[:2000])
    p = model.predict_proba(X[2000:])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    assert rank_auc(pd.Series(p), pd.Series(y[2000:])) > 0.9


def test_lightgbm_learns_a_signal_and_is_deterministic():
    pytest.importorskip("lightgbm")
    X, y, _ = signal_data()

    def fit():
        return make_lightgbm(n_jobs=1, seed=3).set_params(n_estimators=60, min_child_samples=20)

    first = fit().fit(X[:2000], y[:2000]).predict_proba(X[2000:])[:, 1]
    second = fit().fit(X[:2000], y[:2000]).predict_proba(X[2000:])[:, 1]
    assert np.array_equal(first, second)
    assert rank_auc(pd.Series(first), pd.Series(y[2000:])) > 0.9


def test_fit_predict_split_chooses_the_threshold_from_training_data_only():
    X, y, groups = signal_data()
    train, test = slice(0, 2000), slice(2000, 3000)
    a = fit_predict_split(make_logistic, X[train], y[train], groups[train], X[test])
    shifted = X[test] + 100.0  # a very different test set must not move the threshold
    b = fit_predict_split(make_logistic, X[train], y[train], groups[train], shifted)
    assert a.threshold == b.threshold
    assert a.oof_tss == b.oof_tss
    assert a.train_rate == pytest.approx(y[train].mean())
    assert len(a.p_test) == 1000
    assert 0.3 < a.oof_tss <= 1.0
    assert 0.0 < a.threshold < 1.0
    assert not np.array_equal(a.p_test, b.p_test)


class Memorizer:
    """Perfect on rows it was trained on, uninformative on anything else."""

    def fit(self, X, y):
        self.seen_ = {float(x): bool(label) for x, label in zip(X[:, 0], y, strict=True)}
        return self

    def predict_proba(self, X):
        p = np.array([1.0 if self.seen_.get(float(x), 0.5) is True else 0.5 for x in X[:, 0]])
        for i, x in enumerate(X[:, 0]):
            if self.seen_.get(float(x)) is False:
                p[i] = 0.0
        return np.column_stack([1.0 - p, p])


def test_threshold_comes_from_out_of_fold_predictions_not_from_memorised_ones():
    n = 400
    X = np.arange(n, dtype="float64").reshape(-1, 1)
    y = np.random.default_rng(0).random(n) < 0.3
    groups = np.arange(n) // 5
    result = fit_predict_split(Memorizer, X, y, groups, X[:10], n_splits=4)
    # held-out rows are never seen, so every out-of-fold forecast is 0.5: no skill at all.
    # Scored in sample the same model would reach TSS = 1.
    assert result.oof_tss == 0.0
    assert result.threshold == 0.5


def test_best_tss_threshold_breaks_equal_scores_towards_the_higher_threshold():
    # cutting after the 1st or the 3rd forecast both give TSS 0.5: the higher threshold wins
    p = np.array([0.9, 0.8, 0.7, 0.6])
    y = np.array([1, 0, 1, 0])
    assert best_tss_threshold(y, p) == (0.9, pytest.approx(0.5))
