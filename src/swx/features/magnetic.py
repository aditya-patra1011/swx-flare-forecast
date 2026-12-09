"""Per-window magnetic features from the 24 SHARP parameters of a SWAN-SF region.

For every slice (a 12-hour observation window of 60 twelve-minute records) and every
parameter we compute the minimum, maximum, mean, last valid value and the linear trend
(units per hour) over the records with a timestamp in [start, obs_end). Nothing outside the
observation window is touched. Values keep their physical units: scale them in the model
pipeline if the model needs it (trees do not).

Missing values (NaN) are skipped. A statistic is NaN when the window has no valid value for the
parameter, and the trend is NaN with fewer than MIN_SLOPE_POINTS valid values. Two completeness
columns describe how much data each window really had:
    mag_rows_ok         records in which all 24 parameters are valid
    mag_valid_frac_min  smallest per-parameter share of valid records
With trusted_only=True, records whose IS_TMFI flag is not True are treated as missing first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from swx.data.slicing import MAG_COLS

OBS_ROWS = 60
HOURS_PER_ROW = 0.2
MIN_SLOPE_POINTS = 10
STATS = ("min", "max", "mean", "last", "slope")
COMPLETENESS_COLS = ["mag_rows_ok", "mag_valid_frac_min"]


def feature_names() -> list[str]:
    return [f"{p}_{s}" for p in MAG_COLS for s in STATS] + COMPLETENESS_COLS


def window_stats(w: np.ndarray) -> dict[str, np.ndarray]:
    """w has shape (windows, parameters, rows). Each result has shape (windows, parameters)."""
    valid = ~np.isnan(w)
    cnt = valid.sum(axis=2)
    has = cnt > 0
    safe = np.where(has, cnt, 1)

    mean = np.where(has, np.where(valid, w, 0.0).sum(axis=2) / safe, np.nan)
    lo = np.where(has, np.where(valid, w, np.inf).min(axis=2), np.nan)
    hi = np.where(has, np.where(valid, w, -np.inf).max(axis=2), np.nan)

    n_rows = w.shape[2]
    last_idx = n_rows - 1 - np.argmax(valid[:, :, ::-1], axis=2)
    last = np.where(has, np.take_along_axis(w, last_idx[:, :, None], axis=2)[:, :, 0], np.nan)

    t = np.arange(n_rows, dtype="float64") * HOURS_PER_ROW
    t_mean = np.where(has, (valid * t).sum(axis=2) / safe, 0.0)
    tc = np.where(valid, t - t_mean[:, :, None], 0.0)
    yc = np.where(valid, w - mean[:, :, None], 0.0)
    sxx = (tc**2).sum(axis=2)
    sxy = (tc * yc).sum(axis=2)
    ok = (cnt >= MIN_SLOPE_POINTS) & (sxx > 0)
    slope = np.where(ok, sxy / np.where(ok, sxx, 1.0), np.nan)
    return {"min": lo, "max": hi, "mean": mean, "last": last, "slope": slope}


def _region_block(region: pd.DataFrame, slices: pd.DataFrame, trusted_only: bool) -> np.ndarray:
    times = region["Timestamp"].to_numpy(dtype="datetime64[ns]")
    if len(times) > 1 and not (np.diff(times) > np.timedelta64(0, "ns")).all():
        raise ValueError("timestamps must be strictly increasing within a region")
    x = region[MAG_COLS].to_numpy(dtype="float64")
    if trusted_only:
        x = x.copy()
        x[~region["IS_TMFI"].fillna(False).to_numpy(dtype=bool)] = np.nan

    starts = slices["start"].to_numpy(dtype="datetime64[ns]")
    ends = slices["obs_end"].to_numpy(dtype="datetime64[ns]")
    lo = np.searchsorted(times, starts, side="left")
    hi = np.searchsorted(times, ends, side="left")
    ok = (hi - lo) == OBS_ROWS

    out = np.full((len(slices), len(feature_names())), np.nan)
    if ok.any():
        windows = sliding_window_view(x, OBS_ROWS, axis=0)[lo[ok]]  # (k, parameters, rows)
        stats = window_stats(windows)
        stacked = np.stack([stats[name] for name in STATS], axis=2).reshape(len(windows), -1)
        valid = ~np.isnan(windows)
        out[np.ix_(ok, np.arange(stacked.shape[1]))] = stacked
        out[ok, -2] = valid.all(axis=1).sum(axis=1)
        out[ok, -1] = (valid.sum(axis=2) / OBS_ROWS).min(axis=1)
    return out


def build_magnetic_features(
    part: pd.DataFrame, slices: pd.DataFrame, trusted_only: bool = False
) -> pd.DataFrame:
    """Keys (harpnum, start) plus features, row-aligned with `slices` (one partition's slices)."""
    regions = {int(h): g for h, g in part.groupby("harpnum", sort=False)}
    out = np.full((len(slices), len(feature_names())), np.nan)
    for harp, positions in slices.groupby("harpnum").indices.items():
        region = regions.get(int(harp))
        if region is None:
            raise KeyError(f"region {harp} is missing from the partition table")
        out[positions] = _region_block(region, slices.iloc[positions], trusted_only)
    feats = pd.DataFrame(out, columns=feature_names())
    keys = slices[["harpnum", "start"]].reset_index(drop=True)
    return pd.concat([keys, feats], axis=1)
