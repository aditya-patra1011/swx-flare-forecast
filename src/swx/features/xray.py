"""Causal X-ray features from the 1-minute GOES long-band flux.

Every feature for a slice uses only flux minutes up to and including E - guard - 1 minutes,
where E is the (exclusive) end of the observation window. With the default guard of 6 minutes
the last usable minute is E - 7, which is exactly the information horizon of SWAN-SF's own
XR_MAX records (the last record sits at E - 12 and covers up to 5 minutes after itself).

Why a guard: flares are annotated at the 12-minute record nearest to their peak, so a flare
peaking in the last ~6 minutes before E is annotated at E and counts as a prediction-window
flare, even though it happened before E. Features must not see those minutes.

Flux values <= 0 (including the -99999 sentinel in the SWAN-SF addenda) are treated as missing.
All feature values are base-10 logarithms of flux in W m^-2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from swx.ingest.coverage import load_band

GUARD_MIN = 6
WINDOWS_MIN = {"1h": 60, "3h": 180, "6h": 360, "12h": 720}
LAST_MIN = 5
FEATURE_COLS = [
    "xr_last5",
    "xr_delta_1h",
    "xr_max_1h",
    "xr_max_3h",
    "xr_max_6h",
    "xr_max_12h",
    "xr_med_12h",
    "xr_excess_12h",
    "xr_valid_12h",
]


def clean_flux(flux: pd.Series) -> pd.Series:
    """Regular 1-minute, UTC-naive grid; non-positive values become NaN."""
    s = flux.copy()
    index = pd.DatetimeIndex(s.index)
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    s.index = index.floor("min")
    s = s[~s.index.duplicated(keep="first")].sort_index()
    s = s.where(s > 0)
    grid = pd.date_range(s.index.min(), s.index.max(), freq="1min")
    return s.reindex(grid)


def load_xrs_addenda(path: Path) -> pd.Series:
    """The SWAN-SF addenda file XRS_data/fixed_all_xrs_Jun19.csv (columns Timestamp, B_AVG)."""
    raw = pd.read_csv(path, parse_dates=["Timestamp"])
    return clean_flux(raw.set_index("Timestamp")["B_AVG"])


def flux_from_swpc(xray_dir: Path) -> pd.Series:
    """Long-band flux from the archived SWPC feed (electron-corrected `flux` column)."""
    band = load_band(xray_dir)
    return clean_flux(band.set_index("time_tag")["flux"])


def _at(series: pd.Series, pos: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(len(pos), np.nan)
    out[mask] = series.to_numpy()[pos[mask]]
    return out


def causal_features(
    obs_end: pd.Series | pd.DatetimeIndex, flux: pd.Series, guard_min: int = GUARD_MIN
) -> pd.DataFrame:
    """Features for each observation-window end. Rows are NaN where the flux grid has no data."""
    if guard_min < 0:
        raise ValueError("guard_min must be non-negative")
    ends = pd.DatetimeIndex(obs_end)
    if ends.tz is not None:
        ends = ends.tz_convert("UTC").tz_localize(None)

    y = pd.Series(np.log10(flux.to_numpy(dtype="float64")), index=flux.index)
    idx = flux.index.get_indexer(ends)
    pos = idx - 1 - guard_min  # last usable minute
    ok = (idx >= 0) & (pos >= 0)

    out: dict[str, np.ndarray] = {}
    last5 = y.rolling(LAST_MIN, min_periods=3).mean()
    out["xr_last5"] = _at(last5, pos, ok)
    prev_pos = pos - WINDOWS_MIN["1h"]
    out["xr_delta_1h"] = out["xr_last5"] - _at(last5, prev_pos, ok & (prev_pos >= 0))
    for name, w in WINDOWS_MIN.items():
        out[f"xr_max_{name}"] = _at(y.rolling(w, min_periods=1).max(), pos, ok)
    w12 = WINDOWS_MIN["12h"]
    out["xr_med_12h"] = _at(y.rolling(w12, min_periods=w12 // 2).median(), pos, ok)
    out["xr_excess_12h"] = out["xr_max_12h"] - out["xr_med_12h"]
    valid = y.notna().astype("float64").rolling(w12, min_periods=1).sum() / w12
    out["xr_valid_12h"] = _at(valid, pos, ok)
    return pd.DataFrame(out, columns=FEATURE_COLS)


def build_slice_features(
    slices: pd.DataFrame, flux: pd.Series, guard_min: int = GUARD_MIN
) -> pd.DataFrame:
    """Keys (harpnum, start) plus features, row-aligned with `slices`."""
    feats = causal_features(slices["obs_end"], flux, guard_min)
    keys = slices[["harpnum", "start"]].reset_index(drop=True)
    return pd.concat([keys, feats], axis=1)
