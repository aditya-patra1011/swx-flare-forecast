"""Baselines on the development partitions: models, skill scores and paired comparisons.

Forward-chaining splits test on partitions 2, 3 and 4 (partition 5 is locked). Every model is
fitted on training rows only, and its TSS threshold comes from out-of-fold training predictions.
Scores are computed per test partition and averaged with equal weight; intervals resample whole
regions inside each partition. Models are never fitted or tuned on partition 5.

Untuned by design: fixed, conservative hyperparameters. Tuning belongs inside training folds.
"""

import numpy as np
import pandas as pd

from swx.data.protocol import assert_no_locked_partition, development_splits
from swx.data.swansf import INTERIM
from swx.eval.bootstrap import percentile_ci, summarize
from swx.eval.skill import auc_metric, bss_against, hss_at, reliability_table, tss_at
from swx.eval.stratified import StratifiedResampler
from swx.models.baselines import FEATURE_SETS, MODELS, assemble_features, fit_predict_split

SEED = 0
N_BOOT = 500
N_SPLITS = 4
PERSISTENCE_SCORE = "xr_max_12h"
PERSISTENCE_THRESHOLD = -5.0  # log10 of the M1.0 peak flux
RELIABILITY_EDGES = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
OUT = INTERIM / "baseline_predictions.parquet"
COMPARISONS = [
    ("lightgbm both", "persistence"),
    ("lightgbm both", "lightgbm xray"),
    ("lightgbm magnetic", "lightgbm xray"),
    ("lightgbm both", "logreg both"),
]


def fmt(s: dict[str, float]) -> str:
    return f"{s['estimate']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"


def main() -> None:
    slices = pd.read_parquet(INTERIM / "slices.parquet")
    xray = pd.read_parquet(INTERIM / "xray_features.parquet")
    mag = pd.read_parquet(INTERIM / "mag_features.parquet")
    features = assemble_features(slices, xray, mag)
    y_all = slices["y"].to_numpy(dtype=bool)
    harp = slices["harpnum"].to_numpy()
    part = slices["partition"].to_numpy()

    splits = development_splits(slices)
    test_idx = np.concatenate([sp.test for sp in splits])
    assert_no_locked_partition(slices.iloc[test_idx])
    for sp in splits:
        assert_no_locked_partition(slices.iloc[sp.train])
    y, regions, strata = y_all[test_idx], harp[test_idx], part[test_idx]

    forecasts: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray]] = {}
    chosen = []
    rates = {sp.test_partition: float(y_all[sp.train].mean()) for sp in splits}
    for fs, cols in FEATURE_SETS.items():
        X = features[cols].to_numpy(dtype="float64")
        for name, factory in MODELS.items():
            probs, hits = [], []
            for sp in splits:
                res = fit_predict_split(
                    factory,
                    X[sp.train],
                    y_all[sp.train],
                    harp[sp.train],
                    X[sp.test],
                    N_SPLITS,
                    SEED,
                )
                probs.append(res.p_test)
                hits.append(res.p_test >= res.threshold)
                chosen.append(
                    {
                        "model": f"{name} {fs}",
                        "test": f"P{sp.test_partition}",
                        "threshold": res.threshold,
                        "out-of-fold TSS": res.oof_tss,
                    }
                )
            forecasts[f"{name} {fs}"] = (np.concatenate(probs), np.concatenate(hits), y)
            print(f"fitted {name} on {fs} features")

    score = features[PERSISTENCE_SCORE].to_numpy()[test_idx]
    forecasts["persistence"] = (score, np.nan_to_num(score, nan=-99.0) >= PERSISTENCE_THRESHOLD, y)

    resampler = StratifiedResampler(regions, strata, n_boot=N_BOOT, seed=SEED)
    bss_by_stratum = {s: bss_against(rates[s]) for s in resampler.strata}
    results: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    rows = []
    for name, (p, hit, _) in forecasts.items():
        row = {"forecast": name}
        spec = [
            ("AUC", p, auc_metric),
            ("TSS", hit.astype(float), tss_at(0.5)),
            ("HSS", hit.astype(float), hss_at(0.5)),
        ]
        if name != "persistence":
            spec.append(("BSS", p, bss_by_stratum))
        for metric_name, values, metric in spec:
            estimate, _ = resampler.estimate(y, values, metric)
            reps, _ = resampler.replicates(y, values, metric)
            results[(name, metric_name)] = (estimate, reps)
            row[metric_name] = fmt(summarize(estimate, reps))
        rows.append(row)
    print(f"\nMEAN OVER TEST PARTITIONS P2-P4 ({N_BOOT} region resamples per partition, 95% CI)")
    print(pd.DataFrame(rows).set_index("forecast").fillna("").to_string())

    print("\nPAIRED DIFFERENCES (same resamples), first minus second")
    diffs = []
    for a, b in COMPARISONS:
        row = {"comparison": f"{a} - {b}"}
        for metric_name in ("AUC", "TSS"):
            est_a, reps_a = results[(a, metric_name)]
            est_b, reps_b = results[(b, metric_name)]
            delta = reps_a - reps_b
            lo, hi = percentile_ci(delta)
            share = float(np.mean(delta[~np.isnan(delta)] > 0))
            row[metric_name] = f"{est_a - est_b:+.3f} [{lo:+.3f}, {hi:+.3f}] P(>0)={share:.2f}"
        diffs.append(row)
    print(pd.DataFrame(diffs).set_index("comparison").to_string())

    print("\nPER-PARTITION POINT ESTIMATES (AUC / TSS)")
    per_rows = []
    for name, (p, hit, _) in forecasts.items():
        row = {"forecast": name}
        for stratum in resampler.strata:
            m = resampler.masks[stratum]
            auc = auc_metric(y[m], p[m], np.ones(int(m.sum())))
            tss = tss_at(0.5)(y[m], hit[m].astype(float), np.ones(int(m.sum())))
            row[f"P{stratum}"] = f"{auc:.3f} / {tss:.3f}"
        per_rows.append(row)
    print(pd.DataFrame(per_rows).set_index("forecast").to_string())

    print("\nTHRESHOLDS CHOSEN ON TRAINING DATA (forecast = probability >= threshold)")
    print(pd.DataFrame(chosen).round(4).to_string(index=False))

    for name in ("lightgbm both", "logreg both"):
        p = forecasts[name][0]
        table = reliability_table(p, y, RELIABILITY_EDGES)
        print(f"\nRELIABILITY, {name}, test rows of P2-P4 pooled (probability vs observed rate)")
        print(table.round(4).to_string(index=False))

    long = []
    for name, (p, hit, _) in forecasts.items():
        long.append(
            pd.DataFrame(
                {
                    "row": test_idx,
                    "partition": strata,
                    "harpnum": regions,
                    "forecast": name,
                    "score": p,
                    "hit": hit,
                    "y": y,
                }
            )
        )
    pd.concat(long, ignore_index=True).to_parquet(OUT, index=False)
    print(f"\nsaved test-set forecasts to {OUT}")


if __name__ == "__main__":
    main()
