import numpy as np
import pandas as pd
import pytest

from swx.features.xray import (
    FEATURE_COLS,
    build_slice_features,
    causal_features,
    clean_flux,
    flux_from_swpc,
)

T0 = pd.Timestamp("2012-01-01")
E = pd.Timestamp("2012-01-02 12:00")  # end of an observation window, well inside the data
MIN = pd.Timedelta(minutes=1)


def make_flux(n=4320, value=1e-6):
    return pd.Series(value, index=pd.date_range(T0, periods=n, freq="1min"), dtype="float64")


def end_pos(flux, end=E):
    return flux.index.get_loc(end)


def feats(flux, end=E, guard_min=6):
    return causal_features(pd.DatetimeIndex([end]), flux, guard_min).iloc[0]


def test_constant_flux_gives_flat_features():
    f = feats(make_flux())
    assert f["xr_last5"] == pytest.approx(-6.0)
    assert f["xr_delta_1h"] == pytest.approx(0.0)
    for col in ("xr_max_1h", "xr_max_3h", "xr_max_6h", "xr_max_12h", "xr_med_12h"):
        assert f[col] == pytest.approx(-6.0)
    assert f["xr_excess_12h"] == pytest.approx(0.0)
    assert f["xr_valid_12h"] == pytest.approx(1.0)


def test_last_usable_minute_is_seven_minutes_before_the_window_end():
    flux = make_flux()
    e = end_pos(flux)

    flux.iloc[e - 7] = 1e-4  # last usable minute: must be visible
    f = feats(flux)
    assert f["xr_max_1h"] == pytest.approx(-4.0)
    assert f["xr_last5"] == pytest.approx((4 * -6.0 + -4.0) / 5)
    assert f["xr_delta_1h"] == pytest.approx(0.4)
    assert f["xr_med_12h"] == pytest.approx(-6.0)
    assert f["xr_excess_12h"] == pytest.approx(2.0)


def test_guard_hides_the_last_six_minutes_and_everything_after():
    base = feats(make_flux())
    for offset in (-6, -5, -1, 0, 1, 500):
        flux = make_flux()
        flux.iloc[end_pos(flux) + offset] = 1e-3
        pd.testing.assert_series_equal(feats(flux), base)


def test_guard_zero_sees_the_minute_before_the_window_end():
    flux = make_flux()
    flux.iloc[end_pos(flux) - 1] = 1e-4
    assert feats(flux, guard_min=0)["xr_max_1h"] == pytest.approx(-4.0)
    assert feats(flux, guard_min=6)["xr_max_1h"] == pytest.approx(-6.0)


def test_features_ignore_everything_at_or_after_the_guard_boundary_randomly():
    rng = np.random.default_rng(0)
    flux = pd.Series(
        10 ** rng.uniform(-8, -5, 4320), index=pd.date_range(T0, periods=4320, freq="1min")
    )
    e = end_pos(flux)
    altered = flux.copy()
    altered.iloc[e - 6 :] = 10 ** rng.uniform(-8, -3, len(flux) - (e - 6))
    pd.testing.assert_series_equal(feats(flux), feats(altered))

    shifted = flux.copy()
    shifted.iloc[e - 7] *= 100  # the last usable minute does matter
    assert feats(shifted)["xr_last5"] != pytest.approx(feats(flux)["xr_last5"])


def test_non_positive_values_are_missing():
    raw = make_flux()
    e = end_pos(raw)
    last = e - 7
    raw.iloc[last - 59 : last + 1] = -99999.0  # the last usable hour
    f = feats(clean_flux(raw))
    assert np.isnan(f["xr_max_1h"])
    assert np.isnan(f["xr_last5"])
    assert np.isnan(f["xr_delta_1h"])
    assert f["xr_max_3h"] == pytest.approx(-6.0)
    assert f["xr_med_12h"] == pytest.approx(-6.0)
    assert f["xr_valid_12h"] == pytest.approx(660 / 720)


def test_median_needs_at_least_half_of_the_window():
    raw = make_flux()
    last = end_pos(raw) - 7
    raw.iloc[last - 719 : last - 319] = np.nan  # first 400 of the 720 window minutes
    f = feats(raw)
    assert np.isnan(f["xr_med_12h"])
    assert np.isnan(f["xr_excess_12h"])
    assert f["xr_max_12h"] == pytest.approx(-6.0)
    assert f["xr_valid_12h"] == pytest.approx(320 / 720)


def test_rows_without_data_are_nan_not_errors():
    flux = make_flux()
    ends = pd.DatetimeIndex(
        [
            T0 + 3 * MIN,  # too early: no usable minute yet
            flux.index[-1] + MIN,  # beyond the grid
            E + pd.Timedelta(seconds=30),  # off the minute grid
            E,
        ]
    )
    out = causal_features(ends, flux)
    assert out.iloc[:3].isna().all().all()
    assert out.iloc[3].notna().all()


def test_partial_window_at_the_start_of_the_series():
    flux = make_flux()
    f = feats(flux, end=T0 + 100 * MIN)  # usable minutes 0..93
    assert f["xr_max_12h"] == pytest.approx(-6.0)
    assert f["xr_valid_12h"] == pytest.approx(94 / 720)
    assert np.isnan(f["xr_med_12h"])


def test_clean_flux_regularizes_and_marks_bad_values():
    idx = pd.DatetimeIndex(
        [
            "2012-01-01 00:00",
            "2012-01-01 00:01",
            "2012-01-01 00:01",
            "2012-01-01 00:03",
            "2012-01-01 00:04",
        ],
        tz="UTC",
    )
    raw = pd.Series([1e-6, 2e-6, 3e-6, -99999.0, 4e-6], index=idx)
    out = clean_flux(raw)
    assert out.index.tz is None
    assert len(out) == 5
    assert out.index.is_monotonic_increasing
    assert out.iloc[0] == pytest.approx(1e-6)
    assert out.iloc[1] == pytest.approx(2e-6)  # first duplicate wins
    assert np.isnan(out.iloc[2])  # gap
    assert np.isnan(out.iloc[3])  # sentinel
    assert out.iloc[4] == pytest.approx(4e-6)


def test_flux_from_swpc_reads_the_long_band(tmp_path):
    times = pd.date_range("2026-12-05 00:00", periods=10, freq="1min", tz="UTC")
    long_band = pd.DataFrame(
        {
            "time_tag": times,
            "energy": "0.1-0.8nm",
            "satellite": 18,
            "flux": 1e-6 + np.arange(10) * 1e-7,
        }
    )
    short_band = long_band.assign(energy="0.05-0.4nm", flux=9e-9)
    pd.concat([long_band, short_band]).to_parquet(tmp_path / "2026-12-05.parquet", index=False)
    s = flux_from_swpc(tmp_path)
    assert len(s) == 10
    assert s.index.tz is None
    np.testing.assert_allclose(s.to_numpy(), long_band["flux"].to_numpy())


def test_build_slice_features_keeps_keys_and_row_order():
    flux = make_flux()
    slices = pd.DataFrame(
        {
            "harpnum": [7, 8, 7],
            "start": [
                E - pd.Timedelta(hours=12),
                E - pd.Timedelta(hours=11),
                E - pd.Timedelta(hours=10),
            ],
            "obs_end": [E, E + pd.Timedelta(hours=1), E + pd.Timedelta(hours=2)],
        }
    )
    out = build_slice_features(slices, flux)
    assert out["harpnum"].tolist() == [7, 8, 7]
    assert out["start"].tolist() == slices["start"].tolist()
    assert list(out.columns) == ["harpnum", "start", *FEATURE_COLS]
    assert out[FEATURE_COLS].notna().all().all()


def test_negative_guard_is_rejected():
    with pytest.raises(ValueError):
        causal_features(pd.DatetimeIndex([E]), make_flux(), guard_min=-1)
