"""Build slices for all SWAN-SF partitions, print diagnostics, save the slice index."""

import pandas as pd

from swx.data.slicing import LABELS, SliceConfig, forward_chain_splits, make_slices, select_events
from swx.data.swansf import INTERIM, load_annotations, load_partition


def main() -> None:
    cfg = SliceConfig()
    events = select_events(load_annotations(), cfg.source)
    big = events[events["cls"].isin(["M", "X"])]
    frames = []
    for n in range(1, 6):
        part = load_partition(n)
        s = make_slices(part, events, cfg)
        frames.append(s)
        counts = s["label"].value_counts().reindex(LABELS).fillna(0).astype(int)
        harps = part["harpnum"].unique()
        n_flares = int(big["harpnum"].isin(harps).sum())
        hits = int(s["pred_n_M"].sum() + s["pred_n_X"].sum())
        print(
            f"\npartition {n}: {len(s)} slices from {s['harpnum'].nunique()} of {len(harps)} regions"
        )
        print("  labels:", counts.to_dict())
        print(f"  positives (>=M): {int(s['y'].sum())} ({s['y'].mean():.4%})")
        print(f"  N:X ratio = {counts['N'] / max(counts['X'], 1):.1f} (paper, partition 1: ~364)")
        print(
            f"  M/X flares in these regions: {n_flares}; avg slices per flare: {hits / n_flares:.1f}"
        )
        print("  n_obs values:", s["n_obs"].value_counts().head(3).to_dict())
        print(f"  share with complete magnetic data: {(s['n_obs_ok'] == s['n_obs']).mean():.3f}")
        print(f"  mean TMFI share: {(s['n_obs_tmfi'] / s['n_obs']).mean():.3f}")

    slices = pd.concat(frames, ignore_index=True)
    slices.to_parquet(INTERIM / "slices.parquet", index=False)
    print(f"\ntotal slices: {len(slices)}, positives: {int(slices['y'].sum())}")

    print("\nFORWARD-CHAINING SPLITS")
    for sp in forward_chain_splits(slices):
        y = slices["y"].to_numpy()
        print(
            f"  test P{sp.test_partition} (starts {sp.test_start}): train {len(sp.train)} "
            f"({int(y[sp.train].sum())} pos), purged {sp.n_purged} ({sp.n_purged_positive} pos), "
            f"test {len(sp.test)} ({int(y[sp.test].sum())} pos)"
        )


if __name__ == "__main__":
    main()
