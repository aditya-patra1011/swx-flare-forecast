"""Archive NOAA SWPC GOES X-ray data into daily Parquet files.

SWPC only serves rolling windows (at most 7 days), so history exists only
if we archive it ourselves. Every run validates the feed against a contract
and fails loudly if the schema has changed.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger("swx.swpc")

BASE_URL = "https://services.swpc.noaa.gov/json/goes"
XRAY_PATH = "primary/xrays-7-day.json"
FLARE_PATH = "primary/xray-flares-7-day.json"

XRAY_REQUIRED = {"time_tag", "satellite", "flux", "energy"}
XRAY_KEYS = ["time_tag", "satellite", "energy"]
FLARE_REQUIRED = {"begin_time", "max_time", "max_class", "satellite"}
FLARE_KEYS = ["begin_time", "satellite"]


class ContractError(Exception):
    """The feed no longer matches what the pipeline expects."""


def fetch_json(path: str, timeout: int = 30, retries: int = 3) -> list[dict]:
    url = f"{BASE_URL}/{path}"
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "swx-archiver"})
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            log.warning("attempt %d/%d failed for %s : %s", attempt, retries, url, exc)
            time.sleep(2**attempt)
            continue
        if not isinstance(data, list):
            raise ContractError(f"{url}: expected a JSON list, got {type(data).__name__}")
        return data
    raise RuntimeError(f"giving up on {url}") from last_exc


def validate_xrays(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ContractError("xrays: feed returned no records")
    missing = XRAY_REQUIRED - set(df.columns)
    if missing:
        raise ContractError(f"xrays: missing columns {sorted(missing)}")
    out = df.copy()
    out["time_tag"] = pd.to_datetime(out["time_tag"], utc=True, errors="coerce")
    out["flux"] = pd.to_numeric(out["flux"], errors="coerce")
    if out["time_tag"].isna().all():
        raise ContractError("xrays: unparseable time_tag values")
    if out["flux"].isna().all():
        raise ContractError("xrays: flux column has no numeric values")
    return out


def validate_flares(df: pd.DataFrame) -> pd.DataFrame:
    # An empty flare list can be legitimate in a quiet week
    if df.empty:
        return df
    missing = FLARE_REQUIRED - set(df.columns)
    if missing:
        raise ContractError(f"flares: missing columns {sorted(missing)}")
    out = df.copy()
    for col in ("begin_time", "max_time"):
        out[col] = pd.to_datetime(out[col], utc=True, errors="coerce")
    if out["begin_time"].isna().any():
        raise ContractError("flares: unparseable begin_time values")
    return out


def _combine(old: pd.DataFrame | None, new: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    frames = [new] if old is None else [old, new]
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(subset=keys, keep="last").sort_values(keys, ignore_index=True)


def merge_daily(df: pd.DataFrame, out_dir: Path, keys: list[str]) -> list[Path]:
    # Merge rows into one Parqueet file per UTC day. Returns the files that changed.
    out_dir.mkdir(parents=True, exist_ok=True)
    changed: list[Path] = []
    for day, chunk in df.groupby(df["time_tag"].dt.strftime("%Y-%m-%d")):
        path = out_dir / f"{day}.parquet"
        old = pd.read_parquet(path) if path.exists() else None
        combined = _combine(old, chunk, keys)
        if old is not None and combined.equals(old.sort_values(keys, ignore_index=True)):
            continue
        combined.to_parquet(path, index=False)
        changed.append(path)
    return changed


def merge_single(df: pd.DataFrame, path: Path, keys: list[str]) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(path) if path.exists() else None
    combined = _combine(old, df, keys)
    if old is not None and combined.equals(old.sort_values(keys, ignore_index=True)):
        return False
    combined.to_parquet(path, index=False)
    return True


def run(data_dir: Path) -> None:
    xr = validate_xrays(pd.DataFrame(fetch_json(XRAY_PATH)))
    changed = merge_daily(xr, data_dir / "xrays", XRAY_KEYS)
    log.info("xrays: %d rows fetched, %d daily files updated", len(xr), len(changed))

    fl = validate_flares(pd.DataFrame(fetch_json(FLARE_PATH)))
    if not fl.empty:
        updated = merge_single(fl, data_dir / "fllares.parquet", FLARE_KEYS)
        log.info("flares: %d rows fetched , file updated=%s", len(fl), updated)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/swpc"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.data_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
