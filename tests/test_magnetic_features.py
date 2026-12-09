import warnings

import numpy as np
import pandas as pd
import pytest

from swx.data.slicing import MAG_COLS, SliceConfig, make_slices
from swx.features.magnetic import (
    COMPLETENESS_COLS,
    STATS,
    build_magnetic_features,
    feature_names,
    window_stats,
)

T0 = pd.Timestamp("2012-01-01")
STEP = pd.Timedelta(minutes=12)
OBS = 60 * STEP


def make_region(n_rows=120, harp=1, partition=1, t0=T0):
    df = pd.DataFrame({"Timestamp": pd.date_range(t0, periods=n_rows, freq="12min")})
    for col in MAG_COLS:
        df[col] = 1.0
    df["IS_TMFI"] = pd.array([True] * n_rows, dtype="boolean")
    df["harpnum"] = harp
    df["partition"] = partition
    return df


def ramp(region):
    region["TOTUSJH"] = np.arange(len(region), dtype="float64")
    return region


def slices_for(region, row_starts, obs=OBS):
    times = region["Timestamp"]
    starts = [times.iloc[i] for i in row_starts]
    return pd.DataFrame(
        {
            "harpnum": int(region["harpnum"].iloc[0]),
            "partition": int(region["partition"].iloc[0]),
            "start": starts,
            "obs_end": [s + obs for s in starts],
        }
    )


def feats(region, row_starts=(0,), trusted_only=False, **kwargs):
    sl = slices_for(region, row_starts, **kwargs)
    return build_magnetic_features(region, sl, trusted_only=trusted_only)


def test_feature_names_are_complete_and_unique():
    names = feature_names()
    assert len(names) == len(MAG_COLS) * len(STATS) + len(COMPLETENESS_COLS) == 122
    assert len(set(names)) == len(names)
    assert names[:5] == [
        "TOTUSJH_min",
        "TOTUSJH_max",
        "TOTUSJH_mean",
        "TOTUSJH_last",
        "TOTUSJH_slope",
    ]


def test_ramp_statistics_for_two_windows():
    out = feats(ramp(make_region()), row_starts=(0, 5))
    first, second = out.iloc[0], out.iloc[1]
    assert (first["TOTUSJH_min"], first["TOTUSJH_max"]) == (0.0, 59.0)
    assert first["TOTUSJH_mean"] == pytest.approx(29.5)
    assert first["TOTUSJH_last"] == 59.0
    assert first["TOTUSJH_slope"] == pytest.approx(5.0)  # one unit per 12 minutes = 5 per hour
    assert (second["TOTUSJH_min"], second["TOTUSJH_max"]) == (5.0, 64.0)
    assert second["TOTUSJH_mean"] == pytest.approx(34.5)
    assert second["TOTUSJH_last"] == 64.0
    assert second["TOTUSJH_slope"] == pytest.approx(5.0)
    assert out["start"].tolist() == [T0, T0 + 5 * STEP]


def test_constant_parameter_has_zero_trend():
    out = feats(make_region()).iloc[0]
    for stat in ("min", "max", "mean", "last"):
        assert out[f"TOTBSQ_{stat}"] == 1.0
    assert out["TOTBSQ_slope"] == pytest.approx(0.0)
    assert out["mag_rows_ok"] == 60
    assert out["mag_valid_frac_min"] == 1.0


def test_missing_values_are_skipped():
    region = ramp(make_region())
    region["TOTPOT"] = np.arange(len(region), dtype="float64")
    region.loc[0:9, "TOTPOT"] = np.nan
    out = feats(region).iloc[0]
    assert (out["TOTPOT_min"], out["TOTPOT_max"]) == (10.0, 59.0)
    assert out["TOTPOT_mean"] == pytest.approx(34.5)
    assert out["TOTPOT_last"] == 59.0
    assert out["TOTPOT_slope"] == pytest.approx(5.0)
    assert out["mag_rows_ok"] == 50
    assert out["mag_valid_frac_min"] == pytest.approx(50 / 60)


def test_trend_needs_enough_valid_points():
    region = make_region()
    region["TOTUSJZ"] = np.nan
    region.loc[[20, 30, 40], "TOTUSJZ"] = [2.0, 4.0, 9.0]
    out = feats(region).iloc[0]
    assert (out["TOTUSJZ_min"], out["TOTUSJZ_max"]) == (2.0, 9.0)
    assert out["TOTUSJZ_mean"] == pytest.approx(5.0)
    assert out["TOTUSJZ_last"] == 9.0
    assert np.isnan(out["TOTUSJZ_slope"])


def test_all_missing_parameter_gives_nan_without_warnings():
    region = make_region()
    region["ABSNJZH"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = feats(region).iloc[0]
    for stat in STATS:
        assert np.isnan(out[f"ABSNJZH_{stat}"])
    assert out["mag_rows_ok"] == 0
    assert out["mag_valid_frac_min"] == 0.0
    assert out["TOTBSQ_mean"] == 1.0  # other parameters are unaffected


def test_last_is_the_last_valid_value_not_the_last_row():
    region = make_region()
    region["SAVNCPP"] = np.arange(len(region), dtype="float64")
    region.loc[59, "SAVNCPP"] = np.nan
    out = feats(region).iloc[0]
    assert out["SAVNCPP_last"] == 58.0
    assert out["SAVNCPP_max"] == 58.0


def test_trusted_only_masks_untrusted_records():
    region = ramp(make_region())
    region.loc[0:29, "IS_TMFI"] = False
    everything = feats(region).iloc[0]
    trusted = feats(region, trusted_only=True).iloc[0]
    assert everything["TOTUSJH_min"] == 0.0
    assert everything["mag_rows_ok"] == 60
    assert trusted["TOTUSJH_min"] == 30.0
    assert trusted["TOTUSJH_mean"] == pytest.approx(44.5)
    assert trusted["TOTUSJH_slope"] == pytest.approx(5.0)
    assert trusted["mag_rows_ok"] == 30


def test_windows_without_exactly_sixty_records_are_nan():
    short_obs = feats(make_region(), obs=55 * STEP)  # only 55 records fall inside
    assert short_obs[feature_names()].isna().all().all()
    near_end = feats(make_region(n_rows=70), row_starts=(20,))  # only 50 records remain
    assert near_end[feature_names()].isna().all().all()


def test_features_use_only_records_inside_the_window():
    base = ramp(make_region())
    expected = feats(base, row_starts=(5,))
    altered = base.copy()
    altered.loc[0:4, MAG_COLS] = 1e9  # before the window
    altered.loc[65:, MAG_COLS] = 1e9  # at and after the window end
    pd.testing.assert_frame_equal(feats(altered, row_starts=(5,)), expected)


def test_rows_stay_aligned_with_slices_across_regions():
    one = ramp(make_region(harp=1))
    two = make_region(harp=2)
    two["TOTUSJH"] = 3.0
    part = pd.concat([one, two], ignore_index=True)
    sl = pd.concat(
        [slices_for(two, (0,)), slices_for(one, (5,)), slices_for(two, (5,))], ignore_index=True
    )
    out = build_magnetic_features(part, sl)
    assert out["harpnum"].tolist() == [2, 1, 2]
    assert out["TOTUSJH_mean"].tolist() == pytest.approx([3.0, 34.5, 3.0])
    assert out["start"].tolist() == sl["start"].tolist()


def test_unknown_region_is_an_error():
    region = make_region(harp=1)
    with pytest.raises(KeyError):
        build_magnetic_features(region, slices_for(make_region(harp=2), (0,)))


def test_completeness_agrees_with_the_slicer():
    region = make_region(n_rows=300)
    region.loc[3, "USFLUX"] = np.nan
    region.loc[100:104, "EPSX"] = np.nan
    events = pd.DataFrame(columns=["harpnum", "flare_id", "cls", "timestamp"])
    slices = make_slices(region, events, SliceConfig())
    out = build_magnetic_features(region, slices)
    assert len(out) == len(slices) == 25
    assert out["start"].tolist() == slices["start"].tolist()
    assert out["mag_rows_ok"].astype(int).tolist() == slices["n_obs_ok"].tolist()
    assert out["mag_rows_ok"].min() < 60


def test_window_stats_on_a_tiny_array():
    nan = np.nan
    w = np.array([[[1.0, 2.0, nan, 4.0, nan], [nan] * 5]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = window_stats(w)
    assert s["min"][0, 0] == 1.0 and s["max"][0, 0] == 4.0
    assert s["mean"][0, 0] == pytest.approx(7 / 3)
    assert s["last"][0, 0] == 4.0
    assert np.isnan(s["slope"][0, 0])  # 3 valid points: below the minimum for a trend
    assert all(np.isnan(s[name][0, 1]) for name in STATS)
