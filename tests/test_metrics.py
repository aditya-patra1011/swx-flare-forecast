import numpy as np
import pandas as pd
import pytest

from swx.eval.metrics import rank_auc


def auc(scores, labels):
    return rank_auc(pd.Series(scores, dtype="float64"), pd.Series(labels))


def test_perfect_and_reversed_separation():
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert auc([1, 2, 3, 4], [1, 1, 0, 0]) == 0.0


def test_ties_count_half():
    assert auc([5, 5, 5, 5], [0, 1, 0, 1]) == 0.5
    # positives {2, 3}, negatives {1, 2}: pairs give 1, 0.5, 1, 1 -> 3.5 / 4
    assert auc([1, 2, 2, 3], [0, 1, 0, 1]) == pytest.approx(0.875)


def test_missing_scores_are_dropped():
    assert auc([1, np.nan, 3, 4, np.nan], [0, 1, 0, 1, 1]) == 1.0


def test_one_class_gives_nan():
    assert np.isnan(auc([1, 2, 3], [0, 0, 0]))
    assert np.isnan(auc([1, 2, 3], [1, 1, 1]))


def test_works_with_a_non_default_index():
    scores = pd.Series([1.0, 2.0, 3.0, 4.0], index=[10, 20, 30, 40])
    labels = pd.Series([False, False, True, True], index=[10, 20, 30, 40])
    assert rank_auc(scores, labels) == 1.0
