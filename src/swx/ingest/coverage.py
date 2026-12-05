"""Coverage report for the archived SWPC X-ray data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

LONG_BAND = "0.1-0.8nm"
MINUTE = pd.Timedelta(minutes=1)
MIN_GAP = pd.Timedelta(minutes=5)


def load_band(xray_dir: Path, band: str = LONG_BAND) -> pd.DataFrame:
    files = sorted(xray_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files in {xray_dir}")
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    df = df[df["energy"] == band]
    return df.drop_duplicates("time_tag").sort_values("time_tag", ignore_index=True)


def find_gaps(times: pd.Series, min_gap: pd.Timedelta = MIN_GAP) -> pd.DataFrame:
    """Gaps between consecutive timestamps that are longer than min_gap."""
    step = times.diff()
    gaps = pd.DataFrame({"gap_start": times.shift(1), "gap_end": times, "step": step})
    gaps = gaps[gaps["step"] > min_gap].copy()
    gaps["missing_minutes"] = (gaps["step"] / MINUTE).astype(int) - 1
    return gaps.drop(columns="step").reset_index(drop=True)


def daily_coverage(times: pd.Series) -> pd.Series:
    return times.dt.floor("D").value_counts().sort_index()


def report(xray_dir: Path, max_gap_minutes: int) -> int:
    df = load_band(xray_dir)
    times = df["time_tag"]
    gaps = find_gaps(times)
    daily = daily_coverage(times)
    complete = int((daily >= 1440).sum())

    print(f"{len(df)} rows, {times.min()} to {times.max()}")
    print(f"satellites seen: {sorted(df['satellite'].unique().tolist())}")
    print(f"days with data: {len(daily)}; complete days (>=1440 rows): {complete}")
    print(f"gaps over 5 minutes: {len(gaps)}")
    if len(gaps):
        print(gaps.sort_values("missing_minutes", ascending=False).head(10).to_string(index=False))

    worst = int(gaps["missing_minutes"].max()) if len(gaps) else 0
    print(f"largest gap: {worst} minutes (limit {max_gap_minutes})")
    return 1 if worst > max_gap_minutes else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xray-dir", type=Path, default=Path("data/raw/swpc/xrays"))
    parser.add_argument("--max-gap-minutes", type=int, default=90)
    args = parser.parse_args(argv)
    return report(args.xray_dir, args.max_gap_minutes)


if __name__ == "__main__":
    sys.exit(main())
