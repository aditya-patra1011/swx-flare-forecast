# Evaluation protocol

Status: DRAFT, not frozen. Frozen on: (not yet)

## Data and task

- SWAN-SF v1.2 (CC0, doi:10.7910/DVN/EBCFKM): 4,098 active-region series, 2010-05 to 2018-08
  (flare catalog to 2018-12).
- Instance: 12 h observation window, 24 h prediction window, zero latency, 1 h step.
- Target: at least one flare >= M1.0 whose annotation timestamp falls in the prediction window.
  Labels use the union of the NOAA-based and location-based annotations.
- Causal X-ray features use flux only up to 7 minutes before the window end (6-minute guard).

## Partition roles

- P1-P4: development. Forward-chaining splits with test partitions 2, 3 and 4. Each trains on
  earlier partitions only, purging training slices whose prediction window ends after the test
  partition's first slice start.
- P5 (2015-03 to 2019-01): LOCKED final test set. The final model may train on P1-P4.
- Cycle 25 (2019 onward): out-of-time test, to be built from SHARP data.

## Rules

1. No fitting, tuning, feature selection, threshold choice or model comparison may use P5 labels.
2. Development code that receives a slice table calls `assert_no_locked_partition`.
3. `final_split(..., protocol_frozen=True)` is called once, after this file is frozen and the
   commit is tagged `protocol-v1`.
4. Descriptive statistics of P5 that involve no model (counts, data quality) are allowed.
5. Everything run on P5 after freezing is reported, including negative results.

## Disclosure: what was seen on P5 before the lock (December 2026)

- Slice counts, label distribution, base rate (1.31%), data-quality shares (QUALITY==0 0.694,
  IS_TMFI 0.585), region lengths.
- Single-feature rank AUCs of the X-ray features on P5 (xr_max_12h 0.8487, xr_last5 0.8344,
  xr_max_1h 0.8371). No model was fitted on any partition.

## To decide before freezing (after the literature notes)

- Primary and secondary metrics, and the reference for skill scores.
- Whether flare-history features are allowed in the main model.
- Calibration and uncertainty method.
- Bootstrap design (resample whole regions, never slices) and number of resamples.
- Baselines: climatology, persistence, and the NOAA forecast for the live comparison.

- Bootstrap (proposed in code): group by region (HARPNUM), 1000 resamples, 95% percentile
  intervals, paired resamples for model comparisons.
- Primary metric must report same-region (timing) skill next to pooled skill, since 99.7% of
  event/non-event pairs are cross-region.
- Same-region AUC with its paired region-bootstrap interval is reported next to every pooled
  metric; comparisons between forecasts use paired resamples, and a difference whose interval
  contains 0 is reported as "no evidence of a difference".

## Pre-registered ablation: flare history (written before running)

Variants, both on the X-ray and magnetic features of the "both" set:

- A (current): no flare history.
- B: A plus the counts of M-class and X-class flares annotated on the region inside the
  12-hour observation window (obs_n_M, obs_n_X).

Evaluation: development tests P2-P4, logistic regression and LightGBM with the same settings,
same resamples. Metrics: overall AUC, same-region AUC, TSS at the out-of-fold threshold,
Brier skill. Paired differences B - A with 95% region-bootstrap intervals.

Reporting rule: both variants are always reported. B becomes the headline model only if the
paired interval of the same-region AUC difference lies above 0; otherwise A stays the headline.

Not included: B- and C-class counts (detection depends on the solar cycle) and partition 5.

Caveat: the live SWPC flare list record we inspected has no active-region field, so region-level
history may not be available to the live system.

## Decisions made

- Flare-history features are excluded from the main model (pre-registered ablation: no gain in
  same-region AUC; see data-notes.md). The live feed has no region attribution for flares.
