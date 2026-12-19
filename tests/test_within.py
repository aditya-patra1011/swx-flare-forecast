import numpy as np
import pytest

from swx.eval.decompose import auc_decomposition
from swx.eval.stratified import StratifiedResampler
from swx.eval.within import region_pair_stats, stratified_within_auc, within_auc_from_draws


def test_region_pair_stats_hand_computed():
    # region 0: non-event 0.2, event 0.9 -> 1 pair, 1 win; region 1: 0.8 vs 0.6 -> 1 pair, 0 wins
    # region 2 has only non-events: no pairs
    score = [0.2, 0.9, 0.8, 0.6, 0.1, 0.3]
    y = [0, 1, 0, 1, 0, 0]
    codes = [0, 0, 1, 1, 2, 2]
    wins, pairs = region_pair_stats(score, y, codes, 3)
    assert wins.tolist() == [1.0, 0.0, 0.0]
    assert pairs.tolist() == [1.0, 1.0, 0.0]


def test_ties_count_half_and_missing_scores_are_ignored():
    wins, pairs = region_pair_stats([0.5, 0.5, 0.5], [0, 1, 1], [0, 0, 0], 1)
    assert pairs.tolist() == [2.0] and wins.tolist() == [1.0]  # two tied pairs, half credit each
    wins, pairs = region_pair_stats([0.5, np.nan, 0.9], [0, 1, 1], [0, 0, 0], 1)
    assert pairs.tolist() == [1.0] and wins.tolist() == [1.0]


def test_replicates_from_draws_hand_computed():
    wins = np.array([1.0, 0.0])
    pairs = np.array([1.0, 1.0])
    draws = np.array([[1, 1], [2, 0], [0, 2], [0, 0]])
    out = within_auc_from_draws(draws, wins, pairs)
    assert out[:3].tolist() == [0.5, 1.0, 0.0]
    assert np.isnan(out[3])


def test_a_replicate_equals_the_score_of_the_explicitly_resampled_data():
    rng = np.random.default_rng(1)
    n_regions, rows = 8, 12
    codes = np.repeat(np.arange(n_regions), rows)
    y = rng.random(len(codes)) < 0.3
    score = np.round(rng.normal(size=len(codes)) + 0.7 * y, 1)  # ties on purpose
    wins, pairs = region_pair_stats(score, y, codes, n_regions)
    draws = rng.multinomial(n_regions, np.full(n_regions, 1 / n_regions), size=5)
    for b in range(5):
        s_rep, y_rep, g_rep = [], [], []
        for region in range(n_regions):
            for copy in range(draws[b, region]):
                m = codes == region
                s_rep.append(score[m])
                y_rep.append(y[m])
                g_rep.append(np.full(m.sum(), f"{region}-{copy}"))
        explicit = auc_decomposition(
            np.concatenate(s_rep), np.concatenate(y_rep), np.concatenate(g_rep)
        )["auc_within"]
        fast = within_auc_from_draws(draws[b : b + 1], wins, pairs)[0]
        if np.isnan(explicit):
            assert np.isnan(fast)
        else:
            assert fast == pytest.approx(explicit)


def two_partitions(seed=0):
    rng = np.random.default_rng(seed)
    groups, strata, y, timing, identity, weak = [], [], [], [], [], []
    for stratum, n_groups in ((2, 14), (3, 10)):
        for g in range(n_groups):
            rows = 15
            flares = g % 2 == 0
            label = np.zeros(rows, dtype=bool)
            if flares:
                label[rng.integers(0, rows, 3)] = True
            groups += [f"{stratum}-{g}"] * rows
            strata += [stratum] * rows
            y += label.tolist()
            timing += (label * 1.0 + rng.normal(0, 0.1, rows) + 5.0 * g).tolist()
            identity += [float(flares)] * rows
            weak += (0.3 * label + rng.normal(0, 0.5, rows) + 5.0 * g).tolist()
    return (
        np.array(groups),
        np.array(strata),
        np.array(y),
        np.array(timing),
        np.array(identity),
        np.array(weak),
    )


def test_identity_scores_have_no_same_region_skill_and_timing_scores_have_it():
    groups, strata, y, timing, identity, _ = two_partitions()
    strat = StratifiedResampler(groups, strata, n_boot=60, seed=3)
    est_id, _, reps_id, _ = stratified_within_auc(strat, y, identity)
    est_tm, _, reps_tm, _ = stratified_within_auc(strat, y, timing)
    assert est_id == pytest.approx(0.5)
    assert np.allclose(reps_id[np.isfinite(reps_id)], 0.5)
    assert est_tm > 0.95
    assert np.nanmean(reps_tm) > 0.9


def test_stratified_estimate_matches_the_direct_decomposition():
    groups, strata, y, timing, _, _ = two_partitions(seed=2)
    strat = StratifiedResampler(groups, strata, n_boot=10, seed=0)
    est, per, _, _ = stratified_within_auc(strat, y, timing)
    for s in (2, 3):
        m = strata == s
        assert per[s] == pytest.approx(auc_decomposition(timing[m], y[m], groups[m])["auc_within"])
    assert est == pytest.approx((per[2] + per[3]) / 2)


def test_replicates_are_reproducible_and_paired_with_other_metrics():
    groups, strata, y, timing, identity, weak = two_partitions()
    a = stratified_within_auc(StratifiedResampler(groups, strata, 40, 7), y, weak)[2]
    b = stratified_within_auc(StratifiedResampler(groups, strata, 40, 7), y, weak)[2]
    c = stratified_within_auc(StratifiedResampler(groups, strata, 40, 8), y, weak)[2]
    assert np.array_equal(a, b, equal_nan=True)
    assert not np.array_equal(a, c, equal_nan=True)
    assert np.nanstd(a) > 0.01  # a score with partial skill gives replicates that actually vary
    strat = StratifiedResampler(groups, strata, 40, 7)
    diff = stratified_within_auc(strat, y, timing)[2] - stratified_within_auc(strat, y, identity)[2]
    assert np.nanmean(diff) > 0.3
