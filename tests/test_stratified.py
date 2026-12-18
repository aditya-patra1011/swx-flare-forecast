import numpy as np
import pytest

from swx.eval.skill import auc_metric, weighted_auc
from swx.eval.stratified import StratifiedResampler


def two_partitions(seed=0):
    """Partition 2 has 12 regions, partition 3 has 8; the score is informative in both."""
    rng = np.random.default_rng(seed)
    groups, strata, y, p = [], [], [], []
    for stratum, n_groups, shift in ((2, 12, 1.0), (3, 8, 0.4)):
        for g in range(n_groups):
            rows = 20
            event = g % 3 == 0
            groups += [f"{stratum}-{g}"] * rows
            strata += [stratum] * rows
            y += [event] * rows
            p += list(shift * event + rng.normal(0, 1.0, rows))
    return np.array(groups), np.array(strata), np.array(y), np.array(p)


def test_strata_are_sorted_and_each_draws_its_own_number_of_groups():
    groups, strata, _, _ = two_partitions()
    r = StratifiedResampler(groups, strata, n_boot=50, seed=1)
    assert r.strata == [2, 3]
    assert (r.resamplers[2].draws.sum(axis=1) == 12).all()
    assert (r.resamplers[3].draws.sum(axis=1) == 8).all()


def test_estimate_is_the_equal_weight_mean_of_the_stratum_scores():
    groups, strata, y, p = two_partitions()
    r = StratifiedResampler(groups, strata, n_boot=10)
    macro, per = r.estimate(y, p, auc_metric)
    expected = {s: weighted_auc(p[strata == s], y[strata == s]) for s in (2, 3)}
    assert per == pytest.approx(expected)
    assert macro == pytest.approx((expected[2] + expected[3]) / 2)


def test_replicates_are_reproducible_and_depend_on_the_seed():
    groups, strata, y, p = two_partitions()
    a, _ = StratifiedResampler(groups, strata, n_boot=30, seed=4).replicates(y, p, auc_metric)
    b, _ = StratifiedResampler(groups, strata, n_boot=30, seed=4).replicates(y, p, auc_metric)
    c, _ = StratifiedResampler(groups, strata, n_boot=30, seed=5).replicates(y, p, auc_metric)
    assert np.array_equal(a, b, equal_nan=True)
    assert not np.array_equal(a, c, equal_nan=True)


def test_macro_replicate_is_the_mean_of_the_stratum_replicates():
    groups, strata, y, p = two_partitions()
    macro, per = StratifiedResampler(groups, strata, n_boot=40, seed=2).replicates(y, p, auc_metric)
    assert set(per) == {2, 3}
    assert macro == pytest.approx((per[2] + per[3]) / 2, nan_ok=True)


def test_a_metric_can_differ_by_stratum():
    groups, strata, y, p = two_partitions()
    r = StratifiedResampler(groups, strata, n_boot=20, seed=0)
    metric = {2: lambda y, p, w: 1.0, 3: lambda y, p, w: 3.0}
    macro, per = r.replicates(y, p, metric)
    assert (macro == 2.0).all()
    assert (per[2] == 1.0).all() and (per[3] == 3.0).all()
    assert r.estimate(y, p, metric)[0] == 2.0


def test_a_replicate_with_an_undefined_stratum_is_nan():
    groups, strata, y, p = two_partitions()
    y = y.copy()
    y[strata == 3] = False  # partition 3 has no events at all: its AUC is undefined
    macro, per = StratifiedResampler(groups, strata, n_boot=20, seed=0).replicates(y, p, auc_metric)
    assert np.isnan(per[3]).all()
    assert np.isnan(macro).all()


def test_paired_models_share_resamples():
    groups, strata, y, _ = two_partitions()
    noise = np.random.default_rng(3).normal(size=len(y))
    r = StratifiedResampler(groups, strata, n_boot=100, seed=7)
    perfect, _ = r.replicates(y, y.astype(float), auc_metric)
    random, _ = r.replicates(y, noise, auc_metric)
    ok = np.isfinite(perfect) & np.isfinite(random)  # a resample may draw no event region
    assert ok.mean() > 0.8
    assert np.all(perfect[ok] == 1.0)
    assert np.all(perfect[ok] - random[ok] > 0)


def test_shapes_must_match():
    with pytest.raises(ValueError):
        StratifiedResampler(np.arange(4), np.arange(3))
