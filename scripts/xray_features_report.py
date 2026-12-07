"""Build causal X-ray features for every slice and run alignment checks against SWAN-SF."""

from pathlib import Path

import numpy as np
import pandas as pd

from swx.data.protocol import LOCKED_PARTITION
from swx.data.swansf import INTERIM
from swx.features.xray import FEATURE_COLS, build_slice_features, load_xrs_addenda

XRS = Path("data/external/swansf/addenda/XRS_data/fixed_all_xrs_Jun19.csv")
OBS_ROWS = 60
RECORD = pd.Timedelta(minutes=12)


def rank_auc(score: pd.Series, y: pd.Series) -> float:
    """Probability that a random positive outranks a random negative (ties count half)."""
    ok = score.notna().to_numpy()
    s, t = score[ok], y[ok].astype(bool)
    n_pos, n_neg = int(t.sum()), int((~t).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = s.rank(method="average")
    return float((ranks[t].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def swan_obs_max(partition: int) -> pd.DataFrame:
    """log10 of the largest XR_MAX over the 60 records of each observation window."""
    cols = ["harpnum", "Timestamp", "XR_MAX"]
    part = pd.read_parquet(INTERIM / f"partition{partition}.parquet", columns=cols)
    part["XR_MAX"] = part["XR_MAX"].where(part["XR_MAX"] > 0)
    rolled = part.groupby("harpnum")["XR_MAX"].transform(
        lambda s: s.rolling(OBS_ROWS, min_periods=1).max()
    )
    part["swan_max"] = np.log10(rolled)
    return part[["harpnum", "Timestamp", "swan_max"]]


def xr_max_agreement(slices: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n in sorted(slices["partition"].unique()):
        sl = slices.loc[slices["partition"] == n, ["harpnum", "obs_end"]].copy()
        sl["key"] = sl["obs_end"] - RECORD  # timestamp of the last observation record
        merged = sl.merge(
            swan_obs_max(n),
            left_on=["harpnum", "key"],
            right_on=["harpnum", "Timestamp"],
            how="left",
        )
        ours = feats.loc[sl.index, "xr_max_12h"].to_numpy()
        theirs = merged["swan_max"].to_numpy()
        both = np.isfinite(ours) & np.isfinite(theirs)
        equal = np.isclose(ours[both], theirs[both], rtol=0, atol=1e-6)
        rows.append(
            {
                "partition": n,
                "slices": len(sl),
                "both_finite": int(both.sum()),
                "equal_share": float(equal.mean()),
                "only_ours": int((np.isfinite(ours) & ~np.isfinite(theirs)).sum()),
                "only_swan": int((~np.isfinite(ours) & np.isfinite(theirs)).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("partition")


def main() -> None:
    slices = pd.read_parquet(INTERIM / "slices.parquet")
    flux = load_xrs_addenda(XRS)
    print(f"flux grid: {flux.index.min()} to {flux.index.max()}, {flux.isna().mean():.3%} missing")

    guarded = build_slice_features(slices, flux, guard_min=6)
    unguarded = build_slice_features(slices, flux, guard_min=0)
    guarded.to_parquet(INTERIM / "xray_features.parquet", index=False)

    print("\nSHARE OF SLICES WITH A MISSING FEATURE (guard 6)")
    print(guarded[FEATURE_COLS].isna().mean().round(4).to_string())

    print("\nXR_MAX AGREEMENT: ours (guard 6, 720 min) vs max of the 60 SWAN-SF XR_MAX records")
    print(xr_max_agreement(slices, guarded).round(4).to_string())

    print(
        f"\nSINGLE-FEATURE RANK AUC FOR y (>=M within 24 h); partition {LOCKED_PARTITION} is locked"
    )
    rows = []
    for n, idx in slices.groupby("partition").groups.items():
        if n == LOCKED_PARTITION:
            continue
        y = slices.loc[idx, "y"]
        row = {"partition": n}
        for col in ("xr_max_12h", "xr_last5", "xr_max_1h"):
            row[f"{col} g6"] = rank_auc(guarded.loc[idx, col], y)
        for col in ("xr_last5", "xr_max_1h"):
            row[f"{col} g0"] = rank_auc(unguarded.loc[idx, col], y)
        rows.append(row)
    print(pd.DataFrame(rows).set_index("partition").round(4).to_string())


if __name__ == "__main__":
    main()
