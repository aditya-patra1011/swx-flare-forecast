"""Overall and same-region AUC with region-bootstrap intervals, development tests only.

Reads the baseline forecasts saved by baselines_report.py (test partitions P2-P4). The
resampling is identical to that report (same seed, same rows), so the overall AUC column
reproduces its AUC column. The same-region AUC counts only pairs from one region: timing skill.
"""

import numpy as np
import pandas as pd

from swx.data.protocol import assert_no_locked_partition
from swx.data.swansf import INTERIM
from swx.eval.bootstrap import percentile_ci, summarize
from swx.eval.skill import auc_metric
from swx.eval.stratified import StratifiedResampler
from swx.eval.within import stratified_within_auc

SEED = 0
N_BOOT = 500
SINGLE = {
    "TOTUSJH_last (single feature)": "TOTUSJH_last",
    "TOTUSJH_slope (single feature)": "TOTUSJH_slope",
}
COMPARISONS = [
    ("lightgbm both", "logreg both"),
    ("logreg both", "TOTUSJH_last (single feature)"),
    ("lightgbm both", "TOTUSJH_last (single feature)"),
    ("logreg magnetic", "logreg xray"),
    ("logreg magnetic", "persistence"),
]


def fmt(s: dict[str, float]) -> str:
    return f"{s['estimate']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"


def main() -> None:
    forecasts = pd.read_parquet(INTERIM / "baseline_predictions.parquet")
    assert_no_locked_partition(forecasts)
    names = list(dict.fromkeys(forecasts["forecast"]))
    ref = forecasts[forecasts["forecast"] == names[0]]
    rows = ref["row"].to_numpy()
    y = ref["y"].to_numpy(dtype=bool)
    regions = ref["harpnum"].to_numpy()
    strata = ref["partition"].to_numpy()

    scores = {}
    for name in names:
        part = forecasts[forecasts["forecast"] == name]
        assert np.array_equal(part["row"].to_numpy(), rows), "forecasts cover different rows"
        scores[name] = part["score"].to_numpy()
    mag = pd.read_parquet(INTERIM / "mag_features.parquet", columns=list(SINGLE.values()))
    for label, column in SINGLE.items():
        scores[label] = mag[column].to_numpy()[rows]

    strat = StratifiedResampler(regions, strata, n_boot=N_BOOT, seed=SEED)
    within_reps, table, per_part = {}, [], []
    for name, score in scores.items():
        est_all, _ = strat.estimate(y, score, auc_metric)
        reps_all, _ = strat.replicates(y, score, auc_metric)
        est_w, per_w, reps_w, _ = stratified_within_auc(strat, y, score)
        within_reps[name] = (est_w, reps_w)
        table.append(
            {
                "forecast": name,
                "overall AUC": fmt(summarize(est_all, reps_all)),
                "same-region AUC": fmt(summarize(est_w, reps_w)),
            }
        )
        per_part.append({"forecast": name, **{f"P{s}": f"{per_w[s]:.3f}" for s in strat.strata}})
    print(f"MEAN OVER TEST PARTITIONS P2-P4 ({N_BOOT} region resamples per partition, 95% CI)")
    print(pd.DataFrame(table).set_index("forecast").to_string())

    print("\nSAME-REGION AUC BY PARTITION (point estimates)")
    print(pd.DataFrame(per_part).set_index("forecast").to_string())

    print("\nPAIRED DIFFERENCES IN SAME-REGION AUC, first minus second")
    diffs = []
    for a, b in COMPARISONS:
        est_a, reps_a = within_reps[a]
        est_b, reps_b = within_reps[b]
        delta = reps_a - reps_b
        lo, hi = percentile_ci(delta)
        share = float(np.mean(delta[~np.isnan(delta)] > 0))
        diffs.append(
            {
                "comparison": f"{a} - {b}",
                "difference": f"{est_a - est_b:+.3f} [{lo:+.3f}, {hi:+.3f}] P(>0)={share:.2f}",
            }
        )
    print(pd.DataFrame(diffs).set_index("comparison").to_string())

    valid = {n: int(np.isfinite(r[1]).sum()) for n, r in within_reps.items()}
    print(f"\nresamples with a defined same-region AUC (of {N_BOOT}): min {min(valid.values())}")


if __name__ == "__main__":
    main()
