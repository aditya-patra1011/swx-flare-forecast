"""Where does the AUC come from: which regions flare, or when a region flares?

For single features (development partitions P1-P4 only) and for the saved baseline forecasts
(test partitions P2-P4), splits the AUC into same-region pairs (timing skill) and cross-region
pairs (region identity, for example size). Partition 5 is never read.
"""

import numpy as np
import pandas as pd

from swx.data.protocol import assert_no_locked_partition
from swx.data.swansf import INTERIM
from swx.eval.decompose import auc_decomposition

FEATURES = [
    "TOTUSJH_last",
    "TOTUSJZ_last",
    "USFLUX_last",
    "TOTPOT_last",
    "R_VALUE_last",
    "MEANSHR_last",
    "MEANGAM_last",
    "MEANGBT_last",
    "MEANPOT_last",
    "TOTUSJH_slope",
    "USFLUX_slope",
    "xr_max_12h",
]
SHOW = ["auc", "auc_within", "auc_between", "within_share", "mixed_regions"]


def summarize(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    return table.groupby("name", sort=False)[SHOW].mean().round(3)


def main() -> None:
    slices = pd.read_parquet(INTERIM / "slices.parquet")
    dev = slices[slices["partition"] != 5]
    assert_no_locked_partition(dev)
    mag = pd.read_parquet(INTERIM / "mag_features.parquet")
    xray = pd.read_parquet(INTERIM / "xray_features.parquet")
    features = pd.concat([mag.drop(columns=["harpnum", "start"]), xray], axis=1)

    rows = []
    for name in FEATURES:
        for part, g in dev.groupby("partition"):
            out = auc_decomposition(features.loc[g.index, name], g["y"], g["harpnum"])
            rows.append({"name": name, "partition": part, **out})
    print("SINGLE FEATURES, mean over partitions P1-P4 (within = same-region pairs)")
    print(summarize(rows).to_string())

    detail = [r for r in rows if r["name"] == "TOTUSJH_last"]
    print("\nTOTUSJH_last by partition")
    print(pd.DataFrame(detail).set_index("partition")[SHOW].round(3).to_string())

    forecasts = pd.read_parquet(INTERIM / "baseline_predictions.parquet")
    assert_no_locked_partition(forecasts)
    model_rows = []
    for (name, part), g in forecasts.groupby(["forecast", "partition"], sort=False):
        out = auc_decomposition(g["score"], g["y"], g["harpnum"])
        model_rows.append({"name": name, "partition": part, **out})
    print("\nBASELINE FORECASTS, mean over test partitions P2-P4")
    print(summarize(model_rows).to_string())

    pairs = pd.DataFrame(detail)
    print(
        "\nShare of event/non-event pairs that lie inside one region (TOTUSJH_last, mean): "
        f"{np.nanmean(pairs['within_share']):.3f}"
    )


if __name__ == "__main__":
    main()
