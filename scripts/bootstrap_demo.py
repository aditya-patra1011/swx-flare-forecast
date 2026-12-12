"""Persistence baseline with region-level bootstrap intervals, development partitions only.

Forecast: "a flare >= M1.0 will occur in the next 24 h" whenever the X-ray flux in the last
12 hours reached M-class. The threshold is a physical constant, not tuned on any labels.
Intervals resample whole regions; the slice-level interval shows what you would get by wrongly
treating the overlapping slices as independent.
"""

import numpy as np
import pandas as pd

from swx.data.protocol import assert_no_locked_partition, development_splits
from swx.data.swansf import INTERIM
from swx.eval.bootstrap import RegionResampler, summarize
from swx.eval.skill import auc_metric, hss_at, tss_at, weighted_auc

SCORE = "xr_max_12h"
THRESHOLD = -5.0  # log10 of 1e-5 W m^-2, the peak flux of an M1.0 flare
N_BOOT = 1000
N_BOOT_ROWS = 100


def fmt(s: dict[str, float]) -> str:
    return f"{s['estimate']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"


def main() -> None:
    slices = pd.read_parquet(INTERIM / "slices.parquet")
    feats = pd.read_parquet(INTERIM / "xray_features.parquet")
    assert len(slices) == len(feats)
    assert (feats["harpnum"].to_numpy() == slices["harpnum"].to_numpy()).all()

    rows = []
    for sp in development_splits(slices):
        test = slices.iloc[sp.test]
        assert_no_locked_partition(test)
        score = feats[SCORE].iloc[sp.test].to_numpy()
        keep = ~np.isnan(score)
        y = test["y"].to_numpy(dtype=bool)[keep]
        p = score[keep]
        regions = test["harpnum"].to_numpy()[keep]

        by_region = RegionResampler(regions, n_boot=N_BOOT, seed=0)
        by_row = RegionResampler(np.arange(len(y)), n_boot=N_BOOT_ROWS, seed=0)
        ones = np.ones(len(y))
        auc = summarize(weighted_auc(p, y), by_region.replicates(y, p, auc_metric))
        auc_rows = summarize(weighted_auc(p, y), by_row.replicates(y, p, auc_metric))
        tss = summarize(
            tss_at(THRESHOLD)(y, p, ones), by_region.replicates(y, p, tss_at(THRESHOLD))
        )
        hss = summarize(
            hss_at(THRESHOLD)(y, p, ones), by_region.replicates(y, p, hss_at(THRESHOLD))
        )
        rows.append(
            {
                "test": f"P{sp.test_partition}",
                "slices": len(y),
                "regions": by_region.n_groups,
                "event regions": int(pd.Series(regions[y]).nunique()),
                "AUC [95% CI by region]": fmt(auc),
                "CI width ratio region/slice": round(auc["width"] / auc_rows["width"], 1),
                "TSS @ M-class": fmt(tss),
                "HSS @ M-class": fmt(hss),
            }
        )
        print(f"P{sp.test_partition} done ({len(y)} slices)")

    print(f"\nPERSISTENCE BASELINE ({SCORE} >= {THRESHOLD}), development tests only")
    print(pd.DataFrame(rows).set_index("test").T.to_string())


if __name__ == "__main__":
    main()
