import numpy as np
import pytest

from swx.eval.bootstrap import RegionResampler, bootstrap_metric, percentile_ci, summarize
from swx.eval.skill import auc_metric, tss_at, weighted_auc


def clustered_data(seed=0, n_groups=30, rows=40):
    """Outcome and score are properties of the whole group; rows only wobble slightly."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), rows)
    group_y = np.arange(n_groups) % 2 == 0
    group_score = 0.8 * group_y + rng.normal(0, 1.0, n_groups)
    y = group_y[groups]
    p = group_score[groups] + rng.normal(0, 0.2, len(groups))
    return groups, y, p


def test_draws_form_valid_resamples():
    r = RegionResampler(np.repeat(np.arange(25), 4), n_boot=500, seed=1)
    assert r.draws.shape == (500, 25)
    assert (r.draws.sum(axis=1) == 25).all()  # every resample draws as many groups as exist
    assert r.draws.mean() == pytest.approx(1.0, abs=0.02)


def test_resampler_is_reproducible_by_seed():
    groups = np.repeat(np.arange(10), 3)
    a = RegionResampler(groups, n_boot=20, seed=5).draws
    b = RegionResampler(groups, n_boot=20, seed=5).draws
    c = RegionResampler(groups, n_boot=20, seed=6).draws
    assert (a == b).all()
    assert not (a == c).all()


def test_identical_groups_give_a_collapsed_interval():
    groups = np.repeat(np.arange(5), 4)
    y = np.tile([1, 0, 0, 0], 5)
    p = np.tile([0.9, 0.4, 0.3, 0.1], 5)
    r = RegionResampler(groups, n_boot=50, seed=0)
    for metric in (auc_metric, tss_at(0.5)):
        reps = r.replicates(y, p, metric)
        assert np.allclose(reps, metric(y, p, np.ones(20)))


def test_slice_level_resampling_is_overconfident_on_clustered_data():
    groups, y, p = clustered_data()
    by_region = RegionResampler(groups, n_boot=300, seed=1).replicates(y, p, auc_metric)
    by_row = RegionResampler(np.arange(len(y)), n_boot=300, seed=1).replicates(y, p, auc_metric)
    region_lo, region_hi = percentile_ci(by_region)
    row_lo, row_hi = percentile_ci(by_row)
    assert (region_hi - region_lo) > 3 * (row_hi - row_lo)


def test_replicates_centre_near_the_estimate():
    groups, y, p = clustered_data(seed=2)
    reps = RegionResampler(groups, n_boot=400, seed=3).replicates(y, p, auc_metric)
    assert np.nanmean(reps) == pytest.approx(weighted_auc(p, y), abs=0.03)


def test_replicates_without_both_classes_are_nan_and_ignored():
    groups = np.repeat(np.arange(3), 4)
    y = np.array([1, 0, 0, 0] + [0] * 8)  # only group 0 contains an event
    p = np.linspace(0, 1, 12)
    reps = RegionResampler(groups, n_boot=200, seed=0).replicates(y, p, auc_metric)
    assert 0 < np.isnan(reps).sum() < 200
    summary = summarize(weighted_auc(p, y), reps)
    assert summary["n_valid"] == 200 - int(np.isnan(reps).sum())
    assert summary["n_boot"] == 200
    assert np.isfinite(summary["lo"]) and np.isfinite(summary["hi"])


def test_paired_replicates_share_the_same_resamples():
    groups, y, p_good = clustered_data(seed=4)
    rng = np.random.default_rng(9)
    p_noise = rng.normal(size=len(y))
    r = RegionResampler(groups, n_boot=200, seed=7)
    good = r.replicates(y, y.astype(float), auc_metric)  # a perfect forecast
    noise = r.replicates(y, p_noise, auc_metric)
    assert np.all(good == 1.0)
    assert np.all(good - noise > 0)


def test_percentile_ci_values_and_edge_cases():
    assert percentile_ci(np.arange(101), level=0.9) == pytest.approx((5.0, 95.0))
    assert percentile_ci(np.array([np.nan, 1.0, 2.0, 3.0, np.nan]), level=0.5) == pytest.approx(
        (1.5, 2.5)
    )
    lo, hi = percentile_ci(np.array([np.nan, np.nan]))
    assert np.isnan(lo) and np.isnan(hi)
    with pytest.raises(ValueError):
        percentile_ci(np.arange(5), level=1.0)


def test_bootstrap_metric_returns_a_complete_summary():
    groups, y, p = clustered_data(seed=5)
    out = bootstrap_metric(y, p, groups, auc_metric, n_boot=100, seed=0)
    assert set(out) == {"estimate", "lo", "hi", "width", "n_valid", "n_boot"}
    assert out["estimate"] == pytest.approx(weighted_auc(p, y))
    assert out["lo"] <= out["hi"]
    assert out["width"] == pytest.approx(out["hi"] - out["lo"])
    assert out["n_boot"] == 100


def test_inputs_are_validated():
    with pytest.raises(ValueError):
        RegionResampler(np.array([1.0, np.nan, 2.0]))
    with pytest.raises(ValueError):
        RegionResampler(np.arange(3), n_boot=0)
    r = RegionResampler(np.arange(4), n_boot=5)
    with pytest.raises(ValueError):
        r.replicates(np.zeros(3), np.zeros(3), auc_metric)
