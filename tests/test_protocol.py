import numpy as np
import pandas as pd
import pytest

from swx.data.protocol import (
    LOCKED_PARTITION,
    assert_no_locked_partition,
    development_splits,
    final_split,
)
from swx.data.slicing import forward_chain_splits

H = pd.Timedelta(hours=1)
TS = pd.Timestamp("2012-01-01")


def five_partitions(shuffle=False):
    rows = []
    for p in range(1, 6):
        for i in range(4):
            start = TS + pd.Timedelta(days=100 * p) + i * 10 * H
            rows.append(
                {
                    "partition": p,
                    "start": start,
                    "pred_end": start + 36 * H,
                    "y": (i == 0),
                }
            )
    df = pd.DataFrame(rows)
    if shuffle:
        df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    return df


def test_development_tests_on_partitions_two_to_four_only():
    slices = five_partitions()
    splits = development_splits(slices)
    assert [s.test_partition for s in splits] == [2, 3, 4]


def test_partition_five_is_never_in_any_development_split():
    for shuffle in (False, True):
        slices = five_partitions(shuffle)
        locked_rows = set(np.flatnonzero((slices["partition"] == LOCKED_PARTITION).to_numpy()))
        for sp in development_splits(slices):
            assert not locked_rows & set(sp.train.tolist())
            assert not locked_rows & set(sp.test.tolist())


def test_positions_refer_to_the_original_table_and_match_the_full_splits():
    slices = five_partitions(shuffle=True)
    full = {s.test_partition: s for s in forward_chain_splits(slices)}
    for sp in development_splits(slices):
        ref = full[sp.test_partition]
        assert set(sp.train.tolist()) == set(ref.train.tolist())
        assert set(sp.test.tolist()) == set(ref.test.tolist())
        assert (sp.n_purged, sp.n_purged_positive) == (ref.n_purged, ref.n_purged_positive)
        assert (slices.iloc[sp.test]["partition"] == sp.test_partition).all()
        assert (slices.iloc[sp.train]["partition"] < sp.test_partition).all()


def test_final_split_is_refused_until_the_protocol_is_frozen():
    slices = five_partitions()
    with pytest.raises(PermissionError):
        final_split(slices)
    with pytest.raises(PermissionError):
        final_split(slices, protocol_frozen=False)


def test_final_split_tests_on_partition_five_when_unlocked():
    slices = five_partitions()
    sp = final_split(slices, protocol_frozen=True)
    assert sp.test_partition == LOCKED_PARTITION
    assert (slices.iloc[sp.test]["partition"] == LOCKED_PARTITION).all()
    assert (slices.iloc[sp.train]["partition"] < LOCKED_PARTITION).all()


def test_final_split_without_partition_five_slices_fails_clearly():
    slices = five_partitions()
    slices = slices[slices["partition"] != LOCKED_PARTITION].reset_index(drop=True)
    with pytest.raises(ValueError):
        final_split(slices, protocol_frozen=True)


def test_guard_helper_rejects_the_locked_partition_only():
    slices = five_partitions()
    with pytest.raises(ValueError):
        assert_no_locked_partition(slices)
    assert_no_locked_partition(slices[slices["partition"] != LOCKED_PARTITION])
