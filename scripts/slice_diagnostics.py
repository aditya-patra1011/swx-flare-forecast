"""Diagnostics on the slice index: flare coverage, short regions, magnetic data quality."""

import pandas as pd

from swx.data.slicing import select_events
from swx.data.swansf import INTERIM, load_annotations, load_partition

MIN_ROWS = 180  # 36 h at 12-minute cadence: shortest region that can yield one full slice
FULL = 24  # a flare inside a region's interior lies in this many prediction windows


def flare_coverage(
    events: pd.DataFrame, slices: pd.DataFrame, regions: pd.DataFrame
) -> pd.DataFrame:
    big = events[events["cls"].isin(["M", "X"])].copy()
    by_harp = {h: g for h, g in slices.groupby("harpnum")}
    counts = []
    for harp, ts in zip(big["harpnum"], big["timestamp"], strict=True):
        g = by_harp.get(harp)
        if g is None:
            counts.append(0)
            continue
        counts.append(int(((g["pred_start"] <= ts) & (ts < g["pred_end"])).sum()))
    big["n_slices"] = counts
    return big.merge(regions, on="harpnum", how="left")


def summarize_coverage(cov: pd.DataFrame) -> pd.DataFrame:
    short = cov["rows"] < MIN_ROWS
    out = pd.DataFrame(
        {
            "partition": cov["partition"],
            "flare_events": 1,
            "in_short_regions": short.astype(int),
            "zero_slices_kept_region": ((cov["n_slices"] == 0) & ~short).astype(int),
            "partial": cov["n_slices"].between(1, FULL - 1).astype(int),
            "full": (cov["n_slices"] >= FULL).astype(int),
        }
    )
    return out.groupby("partition").sum()


def main() -> None:
    events = select_events(load_annotations())
    slices = pd.read_parquet(INTERIM / "slices.parquet")

    region_frames, quality = [], []
    for n in range(1, 6):
        part = load_partition(n)
        sizes = part.groupby("harpnum").size().rename("rows").reset_index()
        region_frames.append(sizes.assign(partition=n))
        mid_lon = ((part["LON_MIN"] + part["LON_MAX"]) / 2).dropna()
        quality.append(
            {
                "partition": n,
                "IS_TMFI": part["IS_TMFI"].mean(),
                "QUALITY==0": part["QUALITY"].dropna().eq(0).mean(),
                "|mid lon|<=70": mid_lon.abs().le(70).mean(),
                "median_region_rows": sizes["rows"].median(),
                "regions<180rows": (sizes["rows"] < MIN_ROWS).mean(),
            }
        )
    regions = pd.concat(region_frames, ignore_index=True)

    print("M/X FLARE EVENTS BY SLICE COVERAGE (events = distinct (region, flare) pairs)")
    cov = flare_coverage(events, slices, regions)
    print(summarize_coverage(cov).to_string())
    covered = cov[cov["n_slices"] > 0]
    print(f"mean slices per covered event: {covered['n_slices'].mean():.1f}")

    print("\nDATA QUALITY BY PARTITION (share of rows)")
    print(pd.DataFrame(quality).set_index("partition").round(3).to_string())


if __name__ == "__main__":
    main()
