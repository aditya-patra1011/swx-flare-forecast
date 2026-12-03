import json
from pathlib import Path

import pandas as pd
import pytest

from swx.ingest import swpc
from swx.ingest.swpc import (
    XRAY_KEYS,
    XRAY_PATH,
    ContractError,
    fetch_json,
    merge_daily,
    validate_xrays,
)

FLARE_FIXTURE = Path(__file__).parent / "fixtures" / "flares_sample.json"

FIXTURE = Path(__file__).parent / "fixtures" / "xrays_sample.json"


def load_fixture() -> pd.DataFrame:
    return pd.DataFrame(json.loads(FIXTURE.read_text()))


def test_fixture_passes_contract():
    df = validate_xrays(load_fixture())
    assert len(df) > 0
    assert str(df["time_tag"].dt.tz) == "UTC"


def test_missing_column_raises():
    with pytest.raises(ContractError):
        validate_xrays(load_fixture().drop(columns=["flux"]))


def test_merge_is_idempotent(tmp_path):
    df = validate_xrays(load_fixture())
    first = merge_daily(df, tmp_path, XRAY_KEYS)
    second = merge_daily(df, tmp_path, XRAY_KEYS)
    assert first
    assert second == []


def test_overlapping_merges_do_not_duplicate(tmp_path):
    df = validate_xrays(load_fixture())
    half = len(df) // 2
    merge_daily(df.iloc[: half + 10], tmp_path, XRAY_KEYS)
    merge_daily(df.iloc[half - 10 :], tmp_path, XRAY_KEYS)
    total = sum(len(pd.read_parquet(p)) for p in tmp_path.glob("*.parquet"))
    assert total == len(df.drop_duplicates(subset=XRAY_KEYS))


def test_flux_is_observed_minus_electron_correction():
    df = validate_xrays(load_fixture())
    ok = df[["flux", "observed_flux", "electron_correction"]].dropna()
    assert len(ok) > 0
    # Judge error against observed_flux, not flux: when the correction is most
    # of the observed signal, the subtraction cancels and rounding noise looks
    # large relative to the small corrected value.
    err = (ok["flux"] - (ok["observed_flux"] - ok["electron_correction"])).abs()
    assert (err <= 1e-6 * ok["observed_flux"].abs()).all()


def test_run_writes_expected_files(tmp_path, monkeypatch):
    xrays = json.loads(FIXTURE.read_text())
    flares = json.loads(FLARE_FIXTURE.read_text())

    def fake_fetch(path, **kwargs):
        return xrays if path == swpc.XRAY_PATH else flares

    monkeypatch.setattr(swpc, "fetch_json", fake_fetch)
    swpc.run(tmp_path)

    assert (tmp_path / "flares.parquet").exists()
    assert any((tmp_path / "xrays").glob("*.parquet"))


@pytest.mark.live
def test_live_feed_contract_and_freshness():
    df = validate_xrays(pd.DataFrame(fetch_json(XRAY_PATH)))
    assert df["time_tag"].max() > pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3)
