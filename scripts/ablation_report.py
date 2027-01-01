"""Pre-registered flare-history ablation on the development partitions (P2-P4 tests only).

Variant A: X-ray and magnetic features (the saved baseline forecasts, reused as they are).
Variant B: A plus the counts of M and X flares annotated on the region in the observation window.
Same models, same settings, same region resamples (same seed and rows as baselines_report.py).
The decision rule is the one written in docs/protocol.md before this script was run.
Partition 5 is never read.
"""

import numpy as np
import pandas as pd

from swx.data.protocol import assert_no_locked_partition, development_splits
from swx.data.swansf import INTERIM
from swx.eval.bootstrap import percentile_ci, summarize
from swx.eval.skill import auc_metric, bss_against, tss_at
from swx.eval.stratified import StratifiedResampler
from swx.eval.within import stratified_within_auc
from swx.models.ablation import HISTORY_COLS, assemble_with_history
from swx.models.baselines import MODELS, assemble_features, fit_predict_split

SEED = 0
N_BOOT = 500
N_SPLITS = 4
MODEL_NAMES = ("logreg", "lightgbm")
METRICS = ("AUC", "same-region AUC", "TSS", "BSS")
HISTORY_ONLY = "region history only"
OUT = INTERIM / "ablation_predictions.parquet"


def fmt(s: dict[str, float]) -> str:
    return f"{s['estimate']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"


def main() -> None:
    slices = pd.read_parquet(INTERIM / "slices.parquet")
    xray = pd.read_parquet(INTERIM / "xray_features.parquet")
    mag = pd.read_parquet(INTERIM / "mag_features.parquet")
    table_b = assemble_with_history(assemble_features(slices, xray, mag), slices)
    y_all = slices["y"].to_numpy(dtype=bool)
    harp = slices["harpnum"].to_numpy()
    part = slices["partition"].to_numpy()

    splits = development_splits(slices)
    test_idx = np.concatenate([sp.test for sp in splits])
    assert_no_locked_partition(slices.iloc[test_idx])
    for sp in splits:
        assert_no_locked_partition(slices.iloc[sp.train])
    y, regions, strata = y_all[test_idx], harp[test_idx], part[test_idx]
    rates = {sp.test_partition: float(y_all[sp.train].mean()) for sp in splits}

    saved = pd.read_parquet(INTERIM / "baseline_predictions.parquet")
    X_b = table_b.to_numpy(dtype="float64")
    forecasts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in MODEL_NAMES:
        a = saved[saved["forecast"] == f"{name} both"]
        if not np.array_equal(a["row"].to_numpy(), test_idx):
            raise SystemExit("saved baseline forecasts cover other rows: rerun baselines_report.py")
        forecasts[f"{name} A (no history)"] = (a["score"].to_numpy(), a["hit"].to_numpy(dtype=bool))
        probs, hits = [], []
        for sp in splits:
            res = fit_predict_split(
                MODELS[name],
                X_b[sp.train],
                y_all[sp.train],
                harp[sp.train],
                X_b[sp.test],
                N_SPLITS,
                SEED,
            )
            probs.append(res.p_test)
            hits.append(res.p_test >= res.threshold)
        forecasts[f"{name} B (+M/X history)"] = (np.concatenate(probs), np.concatenate(hits))
        print(f"fitted {name} with flare history")
    history = table_b[HISTORY_COLS].to_numpy().sum(axis=1)[test_idx]
    forecasts[HISTORY_ONLY] = (history, history > 0)

    print("\nFLARE HISTORY IN THE TEST PARTITIONS (M and X flares on the region in the last 12 h)")
    rows = []
    for s in sorted(set(strata.tolist())):
        m = strata == s
        has = history[m] > 0
        rows.append(
            {
                "test": f"P{s}",
                "slices": int(m.sum()),
                "share with history": round(float(has.mean()), 4),
                "event rate | history": round(float(y[m][has].mean()), 4) if has.any() else None,
                "event rate | none": round(float(y[m][~has].mean()), 4),
            }
        )
    print(pd.DataFrame(rows).set_index("test").to_string())

    resampler = StratifiedResampler(regions, strata, n_boot=N_BOOT, seed=SEED)
    bss_by_stratum = {s: bss_against(rates[s]) for s in resampler.strata}
    results: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    table, per_part = [], []
    for name, (score, hit) in forecasts.items():
        row = {"forecast": name}
        spec = [("AUC", score, auc_metric), ("TSS", hit.astype(float), tss_at(0.5))]
        if name != HISTORY_ONLY:
            spec.append(("BSS", score, bss_by_stratum))
        for metric_name, values, metric in spec:
            estimate, _ = resampler.estimate(y, values, metric)
            reps, _ = resampler.replicates(y, values, metric)
            results[(name, metric_name)] = (estimate, reps)
            row[metric_name] = fmt(summarize(estimate, reps))
        est_w, per_w, reps_w, _ = stratified_within_auc(resampler, y, score)
        results[(name, "same-region AUC")] = (est_w, reps_w)
        row["same-region AUC"] = fmt(summarize(est_w, reps_w))
        table.append(row)
        per_part.append(
            {"forecast": name, **{f"P{s}": f"{per_w[s]:.3f}" for s in resampler.strata}}
        )
    print(f"\nMEAN OVER TEST PARTITIONS P2-P4 ({N_BOOT} region resamples per partition, 95% CI)")
    print(pd.DataFrame(table).set_index("forecast")[list(METRICS)].fillna("").to_string())

    print("\nSAME-REGION AUC BY PARTITION (point estimates)")
    print(pd.DataFrame(per_part).set_index("forecast").to_string())

    print("\nPAIRED DIFFERENCES, B minus A (same resamples)")
    diffs, verdicts = [], []
    for name in MODEL_NAMES:
        a, b = f"{name} A (no history)", f"{name} B (+M/X history)"
        row = {"model": name}
        for metric_name in METRICS:
            est_a, reps_a = results[(a, metric_name)]
            est_b, reps_b = results[(b, metric_name)]
            delta = reps_b - reps_a
            lo, hi = percentile_ci(delta)
            share = float(np.mean(delta[~np.isnan(delta)] > 0))
            row[metric_name] = f"{est_b - est_a:+.3f} [{lo:+.3f}, {hi:+.3f}] P(>0)={share:.2f}"
            if metric_name == "same-region AUC":
                verdicts.append((name, lo))
        diffs.append(row)
    print(pd.DataFrame(diffs).set_index("model").to_string())

    print("\nPRE-REGISTERED RULE: B is the headline model only if the interval of the same-region")
    print("AUC difference lies above 0; otherwise A stays the headline. Both are always reported.")
    for name, lo in verdicts:
        outcome = "B becomes the headline model" if lo > 0 else "A stays the headline model"
        print(f"  {name}: lower end of the interval {lo:+.3f} -> {outcome}")

    long = []
    for name, (score, hit) in forecasts.items():
        if "B (" in name or name == HISTORY_ONLY:
            long.append(
                pd.DataFrame(
                    {
                        "row": test_idx,
                        "partition": strata,
                        "harpnum": regions,
                        "forecast": name,
                        "score": score,
                        "hit": hit,
                        "y": y,
                    }
                )
            )
    pd.concat(long, ignore_index=True).to_parquet(OUT, index=False)
    print(f"\nsaved forecasts to {OUT}")


if __name__ == "__main__":
    main()
