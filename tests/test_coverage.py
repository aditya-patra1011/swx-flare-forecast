import json
from pathlib import Path

import pandas as pd

from swx.ingest.coverage import LONG_BAND, find_gaps, load_band
from swx.ingest.swpc import XRAY_KEYS, merge_daily, validate_xrays

FIXTURE = Path(__file__).parent / "fixtures" / "xrays_sample.json"


def minute_series(n: int) -> pd.Series:
    return pd.Series(pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC"))


def test_find_gaps_reports_missing_minutes():
    times = minute_series(10).drop([4, 5, 6]).reset_index(drop=True)
    gaps = find_gaps(times, min_gap=pd.Timedelta(minutes=2))
    assert len(gaps) == 1
    assert gaps.loc[0, "missing_minutes"] == 3


def test_find_gaps_empty_when_continuous():
    assert find_gaps(minute_series(10)).empty


def test_load_band_reads_daily_files(tmp_path):
    df = validate_xrays(pd.DataFrame(json.loads(FIXTURE.read_text())))
    merge_daily(df, tmp_path, XRAY_KEYS)
    band = load_band(tmp_path)
    assert (band["energy"] == LONG_BAND).all()
    assert band["time_tag"].is_monotonic_increasing
    assert find_gaps(band["time_tag"]).empty
