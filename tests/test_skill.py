import numpy as np
import pandas as pd
import pytest

from swx.eval.metrics import rank_auc
from swx.eval.skill import (
    auc_metric,
    brier_score,
    brier_skill_score,
    bss_against,
    climatology,
    contingency,
    hss_at,
    hss_from_counts,
    hss_score,
    reliability_table,
    tss_at,
    tss_from_counts,
    tss_score,
    weighted_auc,
)

# three events among ten cases; the forecast hits two, misses one, and raises two false alarms
Y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
YHAT = np.array([1, 1, 0, 1, 1, 0, 0, 0, 0, 0], dtype=bool)


def test_contingency_counts():
    assert contingency(Y, YHAT) == (2.0, 2.0, 1.0, 5.0)


def test_tss_and_hss_hand_computed():
    assert tss_score(Y, YHAT) == pytest.approx(2 / 3 - 2 / 7)  # 8/21
    # 2 (tp*tn - fp*fn) / ((tp+fn)(fn+tn) + (tp+fp)(fp+tn)) = 2*8 / (3*6 + 4*7)
    assert hss_score(Y, YHAT) == pytest.approx(16 / 46)


def test_perfect_and_always_negative_forecasts():
    assert tss_score(Y, Y) == 1.0
    assert hss_score(Y, Y) == 1.0
    never = np.zeros(10, dtype=bool)
    assert tss_score(Y, never) == 0.0
    assert hss_score(Y, never) == 0.0


def test_undefined_cases_are_nan():
    assert np.isnan(tss_from_counts(0, 3, 0, 7))  # no events
    assert np.isnan(tss_from_counts(3, 0, 7, 0))  # no non-events
    assert np.isnan(hss_from_counts(0, 3, 0, 7))
    assert np.isnan(hss_from_counts(0, 0, 0, 0))


def test_weights_equal_repeated_rows():
    w = np.array([2, 1, 1, 3, 1, 1, 1, 1, 1, 1])
    dup = np.repeat(np.arange(10), w)
    assert contingency(Y, YHAT, w) == contingency(Y[dup], YHAT[dup])
    assert tss_score(Y, YHAT, w) == pytest.approx(tss_score(Y[dup], YHAT[dup]))
    assert hss_score(Y, YHAT, w) == pytest.approx(hss_score(Y[dup], YHAT[dup]))


def test_bad_weights_are_rejected():
    with pytest.raises(ValueError):
        contingency(Y, YHAT, np.ones(3))
    with pytest.raises(ValueError):
        contingency(Y, YHAT, -np.ones(10))
    with pytest.raises(ValueError):
        contingency(Y, YHAT[:5])


def test_brier_and_brier_skill_hand_computed():
    p = np.array([0.1, 0.9, 0.2, 0.8])
    y = np.array([0, 1, 0, 1])
    assert brier_score(p, y) == pytest.approx((0.01 + 0.01 + 0.04 + 0.04) / 4)
    assert climatology(y) == 0.5
    assert brier_skill_score(p, y, ref=0.5) == pytest.approx(1 - 0.025 / 0.25)
    assert brier_skill_score(p, y, ref=np.full(4, 0.5)) == pytest.approx(0.9)
    assert brier_skill_score(np.full(4, 0.5), y, ref=0.5) == pytest.approx(0.0)
    # a constant reference of exactly 0 or 1 on data it gets entirely right has no skill scale
    assert np.isnan(brier_skill_score(p, np.zeros(4), ref=0.0))


def test_weighted_brier_matches_repeated_rows():
    p = np.array([0.1, 0.9, 0.2, 0.8])
    y = np.array([0, 1, 0, 1])
    w = np.array([1, 3, 0, 2])
    dup = np.repeat(np.arange(4), w)
    assert brier_score(p, y, w) == pytest.approx(brier_score(p[dup], y[dup]))


def test_probabilities_must_be_valid():
    with pytest.raises(ValueError):
        brier_score(np.array([0.2, 1.2]), np.array([0, 1]))
    with pytest.raises(ValueError):
        brier_score(np.array([0.2, np.nan]), np.array([0, 1]))


def test_reliability_table_hand_computed():
    p = np.array([0.05, 0.05, 0.15, 0.15, 0.15, 0.9, 1.0])
    y = np.array([0, 1, 0, 0, 1, 1, 1])
    table = reliability_table(p, y, edges=[0, 0.1, 0.2, 1.0])
    assert table["n"].tolist() == [2, 3, 2]
    assert table["mean_forecast"].tolist() == pytest.approx([0.05, 0.15, 0.95])
    assert table["observed_freq"].tolist() == pytest.approx([0.5, 1 / 3, 1.0])


def test_reliability_table_empty_bins_and_bad_edges():
    table = reliability_table(np.array([0.05]), np.array([1]), edges=[0, 0.1, 0.5, 1.0])
    assert table["n"].tolist() == [1, 0, 0]
    assert np.isnan(table["observed_freq"].iloc[1])
    with pytest.raises(ValueError):
        reliability_table(np.array([0.05]), np.array([1]), edges=[0.1, 0.5, 1.0])
    with pytest.raises(ValueError):
        reliability_table(np.array([0.05]), np.array([1]), edges=[0, 0.5, 0.5, 1.0])


def test_weighted_auc_hand_computed_and_ties():
    y = np.array([0, 1, 0, 1])
    assert weighted_auc(np.array([1, 2, 2, 3]), y) == pytest.approx(0.875)
    assert weighted_auc(np.array([5, 5, 5, 5]), y) == 0.5
    assert weighted_auc(np.array([1, 2, 3, 4]), np.array([0, 0, 1, 1])) == 1.0
    assert weighted_auc(np.array([1, 2, 3, 4]), np.array([1, 1, 0, 0])) == 0.0


def test_weighted_auc_matches_the_unweighted_helper_and_repeated_rows():
    rng = np.random.default_rng(0)
    s = np.round(rng.normal(size=300), 1)  # many ties
    y = rng.random(300) < 0.3
    assert weighted_auc(s, y) == pytest.approx(rank_auc(pd.Series(s), pd.Series(y)))
    w = rng.integers(0, 4, 300)
    dup = np.repeat(np.arange(300), w)
    assert weighted_auc(s, y, w) == pytest.approx(rank_auc(pd.Series(s[dup]), pd.Series(y[dup])))


def test_weighted_auc_ignores_nan_scores_and_single_class():
    s = np.array([1.0, np.nan, 3.0, 4.0])
    y = np.array([0, 1, 0, 1])
    assert weighted_auc(s, y) == 1.0
    assert np.isnan(weighted_auc(np.array([1.0, 2.0]), np.array([0, 0])))
    assert np.isnan(weighted_auc(np.array([1.0, 2.0]), np.array([1, 1])))


def test_metric_factories_match_the_direct_scores():
    ones = np.ones(10)
    score = np.where(YHAT, 0.9, 0.1)
    assert tss_at(0.5)(Y, score, ones) == pytest.approx(8 / 21)
    assert hss_at(0.5)(Y, score, ones) == pytest.approx(16 / 46)
    assert auc_metric(Y, score, ones) == pytest.approx(weighted_auc(score, Y))
    prob = np.where(Y, 0.8, 0.1)
    assert bss_against(float(Y.mean()))(Y, prob, ones) == pytest.approx(
        brier_skill_score(prob, Y, float(Y.mean()))
    )
