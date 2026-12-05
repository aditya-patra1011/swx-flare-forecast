import pandas as pd
import pytest

from swx.data.slicing import (
    MAG_COLS,
    SliceConfig,
    forward_chain_splits,
    make_slices,
    select_events,
    slice_region,
)
from swx.data.swansf import INTERIM, load_annotations, load_partition

T0 = pd.Timestamp("2012-01-01")
H = pd.Timedelta(hours=1)


def make_region(n_rows=300, harp=1, partition=1, t0=T0):
    df = pd.DataFrame({"Timestamp": pd.date_range(t0, periods=n_rows, freq="12min")})
    for col in MAG_COLS:
        df[col] = 1.0
    df["IS_TMFI"] = True
    df["harpnum"] = harp
    df["partition"] = partition
    return df


def make_events(*items):
    """items: (class, hours after T0, flare id), all for harpnum 1."""
    rows = [
        {"harpnum": 1, "flare_id": fid, "cls": cls, "timestamp": T0 + hours * H}
        for cls, hours, fid in items
    ]
    return pd.DataFrame(rows, columns=["harpnum", "flare_id", "cls", "timestamp"])


def test_window_arithmetic():
    s = slice_region(make_region(), make_events(), SliceConfig())
    assert len(s) == 25
    assert s["start"].iloc[0] == T0
    assert s["start"].iloc[-1] == T0 + 24 * H
    assert (s["n_obs"] == 60).all()
    assert (s["obs_end"] == s["pred_start"]).all()
    assert (s["pred_end"] - s["pred_start"] == 24 * H).all()
    assert (s["label"] == "N").all()
    assert not s["y"].any()


def test_windows_are_half_open():
    s = slice_region(make_region(), make_events(("M", 12, 1)), SliceConfig())
    # the flare sits exactly at the first slice's prediction start
    assert s["y"].tolist() == [True] + [False] * 24
    # observation windows [s, s+12h) contain it only for starts 1h..12h
    assert s["obs_n_M"].tolist() == [0] + [1] * 12 + [0] * 12


def test_each_flare_lands_in_24_prediction_windows():
    s = slice_region(make_region(), make_events(("M", 36, 1)), SliceConfig())
    assert int(s["y"].sum()) == 24
    assert not s["y"].iloc[0]
    assert int(s["pred_n_M"].sum()) == 24


def test_label_is_largest_class_in_prediction_window():
    s = slice_region(make_region(), make_events(("C", 36, 1), ("M", 40, 2)), SliceConfig())
    assert s.iloc[24]["label"] == "M" and s.iloc[24]["y"]
    assert s.iloc[1]["label"] == "C" and not s.iloc[1]["y"]


def test_flare_in_observation_window_is_history_not_label():
    s = slice_region(make_region(), make_events(("M", 5, 1)), SliceConfig())
    assert not s["y"].any()
    assert s["obs_n_M"].tolist() == [1] * 6 + [0] * 19


def test_partial_prediction_windows_are_optional():
    cfg = SliceConfig(require_full_prediction=False)
    assert len(slice_region(make_region(), make_events(), cfg)) == 49


def test_short_region_yields_no_slices():
    assert len(slice_region(make_region(n_rows=100), make_events(), SliceConfig())) == 0


def test_duplicate_timestamps_are_rejected():
    region = make_region()
    region.loc[5, "Timestamp"] = region.loc[4, "Timestamp"]
    with pytest.raises(ValueError):
        slice_region(region, make_events(), SliceConfig())


def test_missing_magnetic_rows_and_tmfi_are_counted():
    region = make_region()
    region.loc[0, "USFLUX"] = None
    region.loc[1, "IS_TMFI"] = False
    s = slice_region(region, make_events(), SliceConfig())
    assert s["n_obs_ok"].iloc[0] == 59
    assert s["n_obs_tmfi"].iloc[0] == 59
    assert (s["n_obs_ok"].iloc[1:] == 60).all()


def test_make_slices_handles_several_regions():
    part = pd.concat([make_region(harp=1), make_region(harp=2)], ignore_index=True)
    s = make_slices(part, make_events(("M", 36, 1)))
    assert len(s) == 50
    assert s.loc[s["harpnum"] == 1, "y"].sum() == 24
    assert not s.loc[s["harpnum"] == 2, "y"].any()


def test_select_events_deduplicates_across_sources():
    ts = T0 + 5 * H
    ann = pd.DataFrame(
        [
            {"harpnum": 1, "flare_id": 7, "cls": "M", "source": "noaa", "timestamp": ts},
            {"harpnum": 1, "flare_id": 7, "cls": "M", "source": "loc", "timestamp": ts},
            {"harpnum": 1, "flare_id": 8, "cls": "X", "source": "noaa", "timestamp": ts},
        ]
    )
    assert len(select_events(ann, "union")) == 2
    assert len(select_events(ann, "noaa")) == 2
    assert len(select_events(ann, "loc")) == 1
    with pytest.raises(ValueError):
        select_events(ann, "both")


def synthetic_slices():
    ts = pd.Timestamp("2012-03-01")
    return pd.DataFrame(
        {
            "partition": [1, 1, 1, 2, 2, 3],
            "start": [ts - 80 * H, ts - 60 * H, ts - 40 * H, ts, ts + 10 * H, ts + 500 * H],
            "pred_end": [ts - H, ts, ts + H, ts + 36 * H, ts + 46 * H, ts + 536 * H],
            "y": [False, False, True, True, False, False],
        }
    )


def test_forward_chain_purges_training_slices_that_reach_the_test_period():
    first, second = forward_chain_splits(synthetic_slices())
    assert first.test_partition == 2
    assert first.train.tolist() == [0, 1]  # pred_end == test start is allowed (half-open)
    assert first.test.tolist() == [3, 4]
    assert (first.n_purged, first.n_purged_positive) == (1, 1)
    assert second.test_partition == 3
    assert second.train.tolist() == [0, 1, 2, 3, 4]
    assert second.n_purged == 0


def test_embargo_widens_the_purge():
    first, _ = forward_chain_splits(synthetic_slices(), embargo=pd.Timedelta(minutes=30))
    assert first.train.tolist() == [0]
    assert first.n_purged == 2


@pytest.mark.data
@pytest.mark.skipif(
    not (INTERIM / "annotations.parquet").exists(),
    reason="run scripts/build_swansf_tables.py first",
)
def test_partition1_slices_respect_basic_invariants():
    part = load_partition(1)
    events = select_events(load_annotations())
    s = make_slices(part, events)
    assert len(s) > 0
    assert (s["pred_end"] - s["pred_start"] == 24 * H).all()
    assert (s["obs_end"] <= s["pred_start"]).all()
    assert (s["n_obs"] <= 60).all()
    region_end = part.groupby("harpnum")["Timestamp"].max() + pd.Timedelta(minutes=12)
    assert (s["pred_end"] <= s["harpnum"].map(region_end)).all()
    assert s["y"].any()
