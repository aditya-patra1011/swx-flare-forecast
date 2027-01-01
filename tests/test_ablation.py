import numpy as np
import pandas as pd
import pytest

from swx.data.slicing import MAG_COLS, SliceConfig, make_slices
from swx.models.ablation import (
    HISTORY_COLS,
    VARIANTS,
    assemble_with_history,
    assert_history_is_causal,
)
from swx.models.baselines import FEATURE_SETS

T0 = pd.Timestamp("2012-01-01")
H = pd.Timedelta(hours=1)


def test_variants_differ_by_exactly_the_two_history_columns():
    assert VARIANTS["A"] == FEATURE_SETS["both"]
    assert VARIANTS["B"] == FEATURE_SETS["both"] + ["obs_n_M", "obs_n_X"]
    assert HISTORY_COLS == ["obs_n_M", "obs_n_X"]
    assert len(VARIANTS["B"]) == len(set(VARIANTS["B"])) == 133


def test_no_label_window_or_small_flare_columns_in_either_variant():
    for names in VARIANTS.values():
        for name in names:
            assert not name.startswith("pred_n_")
            assert name not in {"obs_n_B", "obs_n_C", "y", "label", "partition", "harpnum"}


def make_region(n_rows=300):
    df = pd.DataFrame({"Timestamp": pd.date_range(T0, periods=n_rows, freq="12min")})
    for col in MAG_COLS:
        df[col] = 1.0
    df["IS_TMFI"] = pd.array([True] * n_rows, dtype="boolean")
    df["harpnum"] = 1
    df["partition"] = 1
    return df


def events(*hours):
    rows = [
        {"harpnum": 1, "flare_id": i, "cls": "M", "timestamp": T0 + h * H}
        for i, h in enumerate(hours)
    ]
    return pd.DataFrame(rows, columns=["harpnum", "flare_id", "cls", "timestamp"])


def test_a_flare_exactly_at_the_window_end_is_a_label_not_history():
    slices = make_slices(make_region(), events(5, 12), SliceConfig())
    first = slices.iloc[0]  # observation [0h, 12h), prediction [12h, 36h)
    assert first["obs_n_M"] == 1  # only the flare at 5h
    assert first["pred_n_M"] == 1 and bool(first["y"])  # the flare at 12h is the label
    fifth = slices.iloc[5]  # observation [5h, 17h) holds both flares
    assert fifth["obs_n_M"] == 2


def test_history_does_not_change_when_flares_are_added_to_the_prediction_window():
    before = make_slices(make_region(), events(5, 12), SliceConfig())
    after = make_slices(make_region(), events(5, 12, 20, 30), SliceConfig())
    assert before.iloc[0]["obs_n_M"] == after.iloc[0]["obs_n_M"] == 1
    assert after.iloc[0]["pred_n_M"] == 3
    assert (before["obs_n_M"].iloc[:1] == after["obs_n_M"].iloc[:1]).all()


def test_assemble_with_history_uses_observation_counts_not_label_counts():
    slices = make_slices(make_region(), events(5, 12, 20), SliceConfig())
    features = pd.DataFrame(0.0, index=slices.index, columns=FEATURE_SETS["both"])
    table = assemble_with_history(features, slices)
    assert list(table.columns) == VARIANTS["B"]
    assert table["obs_n_M"].to_numpy().tolist() == slices["obs_n_M"].astype(float).tolist()
    assert table["obs_n_X"].eq(0).all()
    assert not np.array_equal(table["obs_n_M"].to_numpy(), slices["pred_n_M"].to_numpy())


def test_assemble_with_history_rejects_bad_inputs():
    slices = make_slices(make_region(), events(5), SliceConfig())
    features = pd.DataFrame(0.0, index=slices.index, columns=FEATURE_SETS["both"])
    with pytest.raises(ValueError):
        assemble_with_history(features.iloc[:5], slices)
    with pytest.raises(ValueError):
        assemble_with_history(features, slices.drop(columns=["obs_n_X"]))


def test_causality_check_rejects_overlapping_windows():
    slices = make_slices(make_region(), events(5), SliceConfig())
    assert_history_is_causal(slices)
    broken = slices.copy()
    broken["obs_end"] = broken["pred_start"] + H
    with pytest.raises(ValueError):
        assert_history_is_causal(broken)


def test_assemble_with_history_keeps_the_feature_rows_in_order():
    slices = make_slices(make_region(), events(5, 12), SliceConfig())
    features = pd.DataFrame(0.0, index=slices.index, columns=FEATURE_SETS["both"])
    features["xr_last5"] = np.arange(len(slices), dtype="float64")
    table = assemble_with_history(features, slices)
    assert table["xr_last5"].tolist() == list(np.arange(len(slices), dtype="float64"))
    assert table["obs_n_M"].tolist() == slices["obs_n_M"].astype(float).tolist()
