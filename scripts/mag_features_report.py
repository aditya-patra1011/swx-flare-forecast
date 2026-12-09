"""Build per-window magnetic features for every slice and run sanity checks."""

import pandas as pd

from swx.data.protocol import LOCKED_PARTITION, assert_no_locked_partition
from swx.data.slicing import MAG_COLS
from swx.data.swansf import INTERIM
from swx.eval.metrics import rank_auc
from swx.features.magnetic import COMPLETENESS_COLS, build_magnetic_features, feature_names

COLUMNS = ["harpnum", "Timestamp", "IS_TMFI", *MAG_COLS]
TOP = 12


def build_all(slices: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for n in sorted(slices["partition"].unique()):
        part = pd.read_parquet(INTERIM / f"partition{n}.parquet", columns=COLUMNS)
        sub = slices[slices["partition"] == n]
        feats = build_magnetic_features(part, sub)
        feats.index = sub.index
        frames.append(feats)
        print(f"partition {n}: {len(feats)} slices done")
    feats = pd.concat(frames).sort_index()
    assert (feats["harpnum"].to_numpy() == slices["harpnum"].to_numpy()).all()
    assert (feats["start"].to_numpy() == slices["start"].to_numpy()).all()
    return feats


def main() -> None:
    slices = pd.read_parquet(INTERIM / "slices.parquet")
    feats = build_all(slices)
    feats.to_parquet(INTERIM / "mag_features.parquet", index=False)
    stat_cols = [c for c in feature_names() if c not in COMPLETENESS_COLS]

    print("\nCOMPLETENESS AGREES WITH THE SLICER")
    rows_ok = feats["mag_rows_ok"].fillna(-1).astype(int).to_numpy()
    mismatches = int((rows_ok != slices["n_obs_ok"].to_numpy()).sum())
    print(f"slices where mag_rows_ok != n_obs_ok: {mismatches} of {len(slices)}")

    print("\nSHARE OF SLICES WITH MISSING STATISTICS, by partition")
    missing = feats[stat_cols].isna()
    share = pd.DataFrame({"any_nan": missing.any(axis=1), "all_nan": missing.all(axis=1)})
    print(share.groupby(slices["partition"]).mean().round(4).to_string())
    print("most-missing statistics:")
    print(missing.mean().sort_values(ascending=False).head(6).round(4).to_string())

    print("\nmag_valid_frac_min by partition (5%, 25%, 50% quantiles)")
    grouped = feats["mag_valid_frac_min"].groupby(slices["partition"])
    print(grouped.quantile([0.05, 0.25, 0.5]).unstack().round(3).to_string())

    print(f"\nSINGLE-FEATURE RANK AUC, development partitions only (partition {LOCKED_PARTITION}")
    print("is locked). A sanity screen: any real selection happens inside training folds.")
    dev = slices[slices["partition"] != LOCKED_PARTITION]
    assert_no_locked_partition(dev)
    table = {}
    for col in stat_cols:
        table[col] = {
            f"P{p}": rank_auc(feats.loc[g.index, col], g["y"]) for p, g in dev.groupby("partition")
        }
    auc = pd.DataFrame(table).T
    auc["mean"] = auc.mean(axis=1)
    order = (auc["mean"] - 0.5).abs().sort_values(ascending=False).index
    print(f"top {TOP} by distance from 0.5:")
    print(auc.loc[order[:TOP]].round(4).to_string())
    print(
        f"\nshare of the {len(auc)} statistics with mean AUC above 0.5: {(auc['mean'] > 0.5).mean():.2f}"
    )


if __name__ == "__main__":
    main()
