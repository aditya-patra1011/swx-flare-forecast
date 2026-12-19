import itertools

import numpy as np
import pandas as pd
import pytest

from swx.eval.decompose import auc_decomposition
from swx.eval.metrics import rank_auc


def test_pairs_split_into_same_region_and_cross_region_hand_computed():
    # region A: non-event 0.2, event 0.9; region B: non-event 0.8, event 0.6
    # pairs: A-A win, B-B loss (within); event A vs non-event B win, event B vs non-event A win
    score = [0.2, 0.9, 0.8, 0.6]
    y = [0, 1, 0, 1]
    groups = ["A", "A", "B", "B"]
    out = auc_decomposition(score, y, groups)
    assert out["auc"] == pytest.approx(0.75)
    assert out["auc_within"] == pytest.approx(0.5)
    assert out["auc_between"] == pytest.approx(1.0)
    assert out["within_share"] == pytest.approx(0.5)
    assert out["mixed_regions"] == 2 and out["event_regions"] == 2


def test_a_score_that_only_knows_which_region_flares_has_no_within_skill():
    # region A flares twice but its score never changes; region B never flares
    score = [0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1]
    y = [1, 0, 0, 1, 0, 0, 0, 0]
    groups = ["A"] * 4 + ["B"] * 4
    out = auc_decomposition(score, y, groups)
    assert out["auc"] == pytest.approx(10 / 12)
    assert out["auc_within"] == pytest.approx(0.5)
    assert out["auc_between"] == pytest.approx(1.0)
    assert out["mixed_regions"] == 1


def test_a_pure_timing_score_has_within_skill_and_no_between_skill():
    # inside each region the event scores higher; across regions the scores are shifted so that
    # exactly half of the cross-region pairs are won
    score = [0.2, 0.4, 0.6, 0.8]
    y = [0, 1, 0, 1]
    groups = ["A", "A", "B", "B"]
    out = auc_decomposition(score, y, groups)
    assert out["auc_within"] == pytest.approx(1.0)
    assert out["auc_between"] == pytest.approx(0.5)
    assert out["auc"] == pytest.approx(0.75)


def test_overall_auc_matches_the_plain_helper_and_a_brute_force_pair_count():
    rng = np.random.default_rng(0)
    n = 60
    groups = np.repeat(np.arange(6), 10)
    y = rng.random(n) < 0.3
    score = np.round(rng.normal(size=n) + 0.8 * y, 1)  # ties on purpose
    out = auc_decomposition(score, y, groups)
    assert out["auc"] == pytest.approx(rank_auc(pd.Series(score), pd.Series(y)))

    def credit(a, b):
        return 1.0 if a > b else 0.5 if a == b else 0.0

    same = [
        (credit(score[i], score[j]), 1)
        for i, j in itertools.product(range(n), repeat=2)
        if y[i] and not y[j] and groups[i] == groups[j]
    ]
    cross = [
        (credit(score[i], score[j]), 1)
        for i, j in itertools.product(range(n), repeat=2)
        if y[i] and not y[j] and groups[i] != groups[j]
    ]
    assert out["auc_within"] == pytest.approx(sum(c for c, _ in same) / len(same))
    assert out["auc_between"] == pytest.approx(sum(c for c, _ in cross) / len(cross))
    assert out["within_share"] == pytest.approx(len(same) / (len(same) + len(cross)))


def test_missing_scores_are_dropped_and_degenerate_cases_are_nan():
    out = auc_decomposition([0.1, np.nan, 0.9, 0.2], [0, 1, 1, 0], ["A", "A", "B", "B"])
    assert out["auc"] == pytest.approx(1.0)
    none = auc_decomposition([0.1, 0.2], [0, 0], ["A", "B"])
    assert np.isnan(none["auc"]) and none["mixed_regions"] == 0
    one_region = auc_decomposition([0.1, 0.9], [0, 1], ["A", "A"])
    assert one_region["auc_within"] == 1.0 and np.isnan(one_region["auc_between"])
    no_mixed = auc_decomposition([0.9, 0.1], [1, 0], ["A", "B"])
    assert np.isnan(no_mixed["auc_within"]) and no_mixed["auc_between"] == 1.0
