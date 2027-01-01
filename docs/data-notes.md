# Data notes

## SWPC GOES X-ray feed (primary, satellite 18 as of 2026-12-03)

- Two bands per minute: 0.05-0.4nm (short) and 0.1-0.8nm (long).
- `flux` = `observed_flux` - `electron_correlation` (verified on 716 rows, 2026-12-03 sample, tolerance judged related to `electron_correlation`)
- `electron_contamination` (sic) was True for 332/358 short-band rows and 0/358 long-band rows in the 6-hour sample. Single window only: measure on the archive before relying on it
- Flare labels use the long band, which was uncontaminated in this sample.
- Open question: choose `flux` vs `observed_flux` for short-band features

## SWAN-SF (v1.2, CC0, doi:10.7910/DVN/EBCFKM), verified 2026-12-04

- 4,098 tab-separated files in 5 partition folders (805/1045/474/565/1209), 2,879,658 rows,
  12-minute step, one column layout (Timestamp + 54 columns).
- Spans: P1 2010-05-01..2012-03-16, P2 2012-03-02..2013-10-30, P3 2013-10-16..2014-06-15,
  P4 2014-06-02..2015-03-20, P5 2015-03-07..2019-01-07. No cycle-25 data.
- Partitions overlap by ~13 days at every boundary (hypothesis: whole regions assigned by start
  time). M+ flares in the overlaps (flare list, any region): 19/31/18/21. No flare id is
  labeled in two partitions.
- XR_MAX = max of the 1-minute flux over [t-6, t+5] minutes (exact match on 146,194 sampled
  rows): contains 5 minutes of the future. Recompute causally; do not use as given.
  XR_MAX == 0 with XR_QUAL == 12 in 980 rows (0.03%); the raw XRS file uses -99999 as sentinel.
- \*\_LABEL columns hold JSON annotations (magnitude, id, NOAA_AR, narn_source, verification);
  id == flare_id of addenda/goes_flares_integrated.csv (1485/1485 M+X records, classes equal).
  Never features.
- Flare list reproduces the paper: 14,401 flares, 50 X, 742 M; verified 50 X, 730 M.
- 33 verified M+ flares (31 M, 2 X) are in no region file; all 15 listed M flares and both X
  are at |longitude| >= 84.6 deg. Region labels miss ~4.2% of M+ flares.
- Files with M / X flares: noaa-based 191 / 28, loc-based 189 / 26, union 196 / 28; paper says
  178 / 27. Verification does not explain the gap. Unexplained.
- Distinct (M, X) flare ids per partition: P1 (139, 13), P2 (152, 8), P3 (143, 10),
  P4 (143, 13), P5 (133, 4). X-only evaluation infeasible; target is >= M1.0.
- Null rate excluding label columns: 6.29% (most-missing magnetic columns 9.34%).

## Decisions (2026-12-04)

- Target: >= M1.0 in 24 h after a 12 h window, zero latency, 1 h step.
- Association: union of NOAA- and location-based labels; sensitivity with each alone.
- X-ray features recomputed causally from raw flux.
- Forward-chaining splits by partition, purging training slices whose prediction window
  ends after the test partition's first timestamp.
- Flare-history columns only in a with/without ablation. \*\_LABEL columns never features.

## SWPC archive status (2026-12-05)

- Archive spans 2026-11-26 20:46 to 2026-12-05 08:30 UTC (long band): 12,221 rows, 4 minutes
  short of a gapless record, no gap over 5 minutes, satellite 18 only.
- Scheduled runs (cron 17 _/6 _ \* \*, UTC): 2 runs for the 6 slots since first push, each
  45-70 minutes late. Cause (skipped vs delayed) unknown.
- Re-running an old run replays the original commit's workflow file, not the current one.
  Test workflow changes with "Run workflow".

- 2026-12-05: a Re-run of a scheduled archive run failed with an add/add conflict on
  xrays/2026-12-05.parquet (binary, cannot be merged). Re-runs replay the original commit and
  workflow file. No data lost (later runs covered the interval). Rule: test workflow changes
  with "Run workflow", never "Re-run". Possible hardening (not done): on a rejected push,
  reset to origin/master and re-run the idempotent archiver.

## Slice index (2026-12-05), 12 h observation / 24 h prediction / 1 h step, target >= M1.0

- 447,265 slices, 9,942 positives (>=M). Per partition (slices, positive rate): P1 91,242
  2.31%; P2 118,167 1.82%; P3 52,602 4.03%; P4 64,018 3.09%; P5 121,236 1.31%.
- 871 of 4,098 regions (21%) have < 36 h of data and yield no slices.
- ~21-22 slices per flare event (max 24). Positives are heavily overlapping: bootstrap by region,
  not by slice. ~224 regions contain an M or X flare at most (~40 per partition).
- N:X ratio in P1 is 297 (paper: 1:364). Unexplained, within ~18%.
- Only 70-78% of slices have all 60 observation rows magnetically complete. TMFI share per
  partition: 0.83 / 0.80 / 0.84 / 0.85 / 0.62 (P5 low, cause unknown).
- B-class share of slices: 10.2 / 6.5 / 1.7 / 1.9 / 10.7 % (P1..P5), consistent with weak
  flares being missed at high activity. Do not use B/C labels across partitions.
- Forward-chaining purge: removes 1,140 / 1,395 / 1,160 / 1,215 training slices for test P2..P5
  (7.5 / 4.0 / 1.8 / 2.7 % of earlier positives).
- Some flares are annotated on two regions within one partition (event rows exceed distinct
  flare ids by 0/2/0/4/1).

## Slice diagnostics (2026-12-05)

- M/X flare events per partition: 152 / 162 / 153 / 160 / 138. In regions with < 36 h of data
  (no slices): 0 in every partition, so dropping the 871 short regions loses no positives.
- Events with zero slices in kept regions: 4 / 11 / 2 / 8 / 4 (29 of 765, 3.8%). Expected cause
  (unchecked): flares in the first 12 h of a region's record, which have no observation window.
  Full coverage (24 slices): 131 / 131 / 131 / 135 / 113 events; mean 22.6 per covered event.
- Unattributable M+ flares (29 zero-slice events + 33 flares in no region file, ~8%) must count
  as misses in any full-disk evaluation.
- Data quality by partition (share of rows): QUALITY==0: 0.941 / 0.927 / 0.950 / 0.953 / 0.694;
  IS_TMFI: 0.781 / 0.754 / 0.776 / 0.793 / 0.585. P5 has ~31% quality-flagged rows against 5-7%
  elsewhere; longitude proxy (|mid lon| <= 70) is stable at 0.91-0.93. Report P5 results
  stratified by data quality.
- Median region length 578-691 rows (~4.8-5.8 days).

## X-ray features (2026-12-06)

- SWAN-SF's last observation record sits at E-12 min and its XR_MAX reaches only E-7, so XR_MAX
  does not overlap the prediction window. The 60 records together cover E-726..E-7 (720 min).
- Annotation rounding: a flare peaking in (E-6, E) is annotated at E and labeled as a
  prediction-window flare although it happened before E. Features stop at E-7 (6-minute guard),
  the same horizon as SWAN-SF. guard_min=0 is kept for an ablation.
- We still recompute from raw 1-minute flux: one code path for the SWAN-SF era and the live feed.
- Features (log10 flux): xr*last5, xr_delta_1h, xr_max*{1h,3h,6h,12h}, xr_med_12h,
  xr_excess_12h, xr_valid_12h. Non-positive flux is missing. Output: xray_features.parquet.

## X-ray feature report (2026-12-06)

- Flux grid 2010-01-01..2019-06-30, 0.788% missing (non-positive). Slices missing a feature:
  xr_last5 1.15%, xr_delta_1h 2.01%, xr_max_1h 0.29%, xr_max_12h 0.07% (303 slices).
- Our xr_max_12h (guard 6) equals log10 of the max of the 60 SWAN-SF XR_MAX records (<= 1e-6)
  on all 446,962 slices where both exist; the other 303 are missing in both. The window
  derivation, flux alignment and missing-data rule agree with SWAN-SF.
- Single-feature rank AUC for y (xr_max_12h, guard 6) per partition: 0.797 / 0.750 / 0.674 /
  0.686 / 0.849. Persistence from X-ray flux is a strong baseline for any model to beat.
- guard 0 vs guard 6 changes these AUCs by at most 0.002, mixed sign: no measurable effect.

## Magnetic features (December 2026)

- 24 SHARP parameters x (min, max, mean, last valid, trend per hour) over each 60-record
  observation window = 120 columns, plus mag_rows_ok and mag_valid_frac_min.
- Missing records are skipped; the trend needs >= 10 valid records; windows without exactly 60
  records are all-NaN (none occur in the current slices).
- Untrusted (IS_TMFI false) records are kept by default. trusted_only=True masks them and is
  reserved for an ablation.
- Flare-count and flare-label columns are not features.
- Output: data/interim/swansf/mag_features.parquet, row-aligned with slices.parquet.

## Magnetic feature report (December 2026)

- mag_rows_ok equals the slicer's n_obs_ok on all 447,265 slices.
- Slices with every magnetic statistic missing: 1.15 / 1.76 / 0.79 / 0.35 / 0.77 % (P1..P5);
  with any statistic missing: 1.85 / 3.70 / 1.43 / 0.95 / 1.41 %. Most-missing statistics are the
  trends (2.04%), which need >= 10 valid records.
- mag_valid_frac_min median is 1.0 in every partition; 5% quantile 0.65 / 0.37 / 0.67 / 0.73 /
  0.68. P2 has the gappiest windows.
- Single-feature rank AUC on P1-P4 (screening only): TOTUSJH_last 0.938, ABSNJZH_max 0.938,
  TOTUSJH_max 0.936, SAVNCPP_max 0.936 (means; per-partition range 0.91-0.95), far above the
  best X-ray feature (xr_max_12h, 0.67-0.80). The top statistics are extensive quantities
  (region-wide sums) or R_VALUE, so part of this is region size: which regions flare, not when.
- Open: policy for the ~1% of slices with no magnetic data (proposal: keep, fall back to X-ray
  features, report separately, never drop silently).
- Policy for slices with no usable magnetic data (about 1%).

## Evaluation toolkit (December 2026)

- Skill scores in src/swx/eval/skill.py: TSS = hit rate - false alarm rate; HSS = 2(tp*tn -
  fp*fn) / ((tp+fn)(fn+tn) + (tp+fp)(fp+tn)); Brier skill = 1 - BS/BS_ref; reliability table
  with explicit bin edges; AUC with row weights. Undefined cases (no events or no non-events)
  return NaN.
- Region bootstrap (src/swx/eval/bootstrap.py): each replicate draws as many whole regions
  as exist, with replacement; row weight = times its region was drawn. One resampler is shared
  by all models compared on the same rows (paired replicates). Percentile intervals.
- Simulated clustered data: slice-level resampling gives an interval ~6x too narrow.
- Limit: coexisting regions share X-ray flux and flare clusters, so region-level intervals can
  be optimistic. A coarser grouping (solar rotation) is available through `groups`.

## Persistence baseline with region bootstrap (December 2026)

Forecast: xr_max_12h >= -5.0 (M-class flux in the last 12 h). 1000 region resamples, 95% percentile
intervals, development test partitions only.

| test | slices  | regions | event regions | AUC                  | TSS                  | HSS                  |
| ---- | ------- | ------- | ------------- | -------------------- | -------------------- | -------------------- |
| P2   | 117,972 | 843     | 48            | 0.750 [0.686, 0.799] | 0.239 [0.128, 0.332] | 0.077 [0.035, 0.123] |
| P3   | 52,597  | 366     | 39            | 0.674 [0.616, 0.720] | 0.217 [0.112, 0.298] | 0.065 [0.027, 0.100] |
| P4   | 63,998  | 439     | 31            | 0.686 [0.603, 0.747] | 0.220 [0.081, 0.321] | 0.059 [0.015, 0.108] |

- Region-level AUC intervals are 4.9-8.0x wider than slice-level intervals.
- AUC estimates equal the earlier single-feature screen: weighted_auc agrees with rank_auc.
- The AUC differences between partitions lie within the intervals: no evidence they differ.
- P2 lost one region (844 -> 843), presumably because none of its slices had a usable score.

## Baseline results (December 2026), mean over test partitions P2-P4, 95% region-bootstrap CI

| forecast          | AUC                  | TSS                  | HSS                  | BSS                    |
| ----------------- | -------------------- | -------------------- | -------------------- | ---------------------- |
| logreg xray       | 0.722 [0.676, 0.754] | 0.277 [0.232, 0.312] | 0.029 [0.020, 0.037] | -0.001 [-0.047, 0.027] |
| lightgbm xray     | 0.710 [0.665, 0.743] | 0.279 [0.234, 0.315] | 0.029 [0.020, 0.037] | 0.009 [-0.034, 0.033]  |
| logreg magnetic   | 0.945 [0.932, 0.955] | 0.738 [0.699, 0.770] | 0.209 [0.170, 0.247] | 0.274 [0.181, 0.338]   |
| lightgbm magnetic | 0.945 [0.932, 0.955] | 0.730 [0.699, 0.758] | 0.170 [0.135, 0.204] | 0.202 [0.101, 0.278]   |
| logreg both       | 0.947 [0.934, 0.957] | 0.738 [0.700, 0.770] | 0.187 [0.150, 0.222] | 0.273 [0.174, 0.340]   |
| lightgbm both     | 0.947 [0.935, 0.957] | 0.742 [0.707, 0.772] | 0.186 [0.149, 0.219] | 0.222 [0.115, 0.294]   |
| persistence       | 0.703 [0.664, 0.731] | 0.225 [0.157, 0.274] | 0.067 [0.041, 0.091] | n/a                    |

- Paired differences: lightgbm both - persistence: AUC +0.244 [+0.219, +0.277], TSS +0.517
  [+0.467, +0.582]. lightgbm magnetic - lightgbm xray: AUC +0.235, TSS +0.451, both far from 0.
  lightgbm both - logreg both: AUC +0.000 [-0.004, +0.005], TSS +0.004 [-0.011, +0.022].
- A single region-size feature (TOTUSJH_last) reaches mean AUC 0.936 on P2-P4; the full models
  add about +0.011. Working hypothesis: most skill is "which regions flare", not "when".
- TSS-optimal thresholds are very low (0.0006-0.033) and give HSS 0.17-0.21 despite TSS 0.74.
- Calibration (pooled P2-P4): lightgbm forecasts below 0.1 are 1.7-5x too low and the top bin
  is overconfident (0.70 forecast vs 0.53 observed); logreg is much closer.
- X-ray models: out-of-fold TSS on training (0.43-0.46) exceeds test TSS (0.21-0.36);
  magnetic models do not show this gap. One run: hypothesis, not a finding.

## Why TOTUSJH_last scores well (December 2026)

- TOTUSJH is the total unsigned current helicity, a sum over the whole patch of |Bz \* Jz|, from
  the SDO/HMI SHARP pipeline: an extensive quantity.
- It reaches mean AUC 0.936 on P2-P4. Independent studies on SWAN-SF and SHARP rank the same
  features on top (ABSNJZH, SAVNCPP, TOTUSJH, TOTBSQ, TOTUSJZ, R_VALUE, USFLUX), so this is not
  a quirk of our pipeline. The documented pipeline uses magnetic data only.
- Open: whether it works by identifying flare-prone regions or by timing. Test:
  scripts/auc_decomposition.py (same-region versus cross-region pairs).

## AUC decomposition (December 2026)

- Only 0.3% of event/non-event pairs lie inside one region, so pooled AUC is almost entirely
  cross-region: TOTUSJH_last overall 0.938, cross-region 0.939, same-region 0.701 (by partition
  0.717 / 0.687 / 0.665 / 0.737; 31-48 regions with both classes per partition).
- Same-region AUC, single features: TOTUSJH_last 0.701, TOTPOT_last 0.683, TOTUSJZ_last 0.674,
  R_VALUE_last 0.643, USFLUX_last 0.633, TOTUSJH_slope 0.608, xr_max_12h 0.596; intensive
  features 0.55-0.57.
- Intensive features also separate regions (MEANSHR_last 0.834, MEANGAM_last 0.807), so
  "region identity" is not only size. MEANGBT_last runs the other way (AUC 0.233).
- Baselines, same-region AUC: logreg/lightgbm on magnetic or both 0.70-0.71, equal to the single
  feature TOTUSJH_last (0.701); X-ray models 0.60; persistence 0.576. No intervals yet: the
  differences among the magnetic models are within noise.
- xr_max_12h is Sun-wide: its cross-region AUC (0.727) reflects flares clustering in time.
- A timing leak should raise same-region AUC sharply; 0.70 shows no sign of one.

## Same-region AUC with region bootstrap (December 2026)

Mean over test partitions P2-P4, 500 region resamples per partition, 95% intervals. The overall
AUC column reproduces the baselines report; same-region point estimates equal the decomposition.

| forecast                       | overall AUC          | same-region AUC      |
| ------------------------------ | -------------------- | -------------------- |
| logreg xray                    | 0.722 [0.676, 0.754] | 0.601 [0.562, 0.639] |
| lightgbm xray                  | 0.710 [0.665, 0.743] | 0.598 [0.559, 0.634] |
| logreg magnetic                | 0.945 [0.932, 0.955] | 0.714 [0.679, 0.750] |
| lightgbm magnetic              | 0.945 [0.932, 0.955] | 0.700 [0.664, 0.739] |
| logreg both                    | 0.947 [0.934, 0.957] | 0.711 [0.678, 0.747] |
| lightgbm both                  | 0.947 [0.935, 0.957] | 0.699 [0.664, 0.736] |
| persistence                    | 0.703 [0.664, 0.731] | 0.576 [0.540, 0.612] |
| TOTUSJH_last (single feature)  | 0.936 [0.922, 0.948] | 0.696 [0.659, 0.734] |
| TOTUSJH_slope (single feature) | 0.610 [0.574, 0.644] | 0.601 [0.564, 0.638] |

- Paired differences in same-region AUC: lightgbm both - logreg both -0.012 [-0.037, +0.015];
  logreg both - TOTUSJH_last +0.015 [-0.016, +0.048]; lightgbm both - TOTUSJH_last +0.003
  [-0.027, +0.040]; logreg magnetic - logreg xray +0.113 [+0.075, +0.154]; logreg magnetic -
  persistence +0.138 [+0.098, +0.179].
- No evidence that any model beats the single feature TOTUSJH_last at timing; an advantage, if
  any, is probably below ~0.05 AUC. Magnetic models clearly beat X-ray models at timing.
- Same-region AUC by partition (P2/P3/P4): TOTUSJH_last 0.687/0.665/0.737, logreg magnetic
  0.677/0.696/0.770, lightgbm both 0.678/0.693/0.726, persistence 0.553/0.574/0.602.
- Untested lead: TOTUSJH_slope alone matches the X-ray models at timing (0.601 vs 0.601/0.598).
- Hypothesis (untested): the timing signal may reflect a region's life cycle, not precursors.
- Not yet done: paired interval for the pooled AUC of the models vs the single feature.

## Flare-history ablation, pre-registered (December 2026)

Variant A: X-ray + magnetic features. Variant B: A + counts of M and X flares on the region in the
12-hour observation window. Mean over test partitions P2-P4, 500 region resamples, 95% CI.
Variant A rows reproduce the baselines and same-region tables exactly.

| forecast            | AUC                  | same-region AUC      | TSS                  | BSS                  |
| ------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| logreg A            | 0.947 [0.934, 0.957] | 0.711 [0.678, 0.747] | 0.738 [0.700, 0.770] | 0.273 [0.174, 0.340] |
| logreg B            | 0.948 [0.935, 0.957] | 0.708 [0.675, 0.745] | 0.744 [0.709, 0.773] | 0.280 [0.184, 0.345] |
| lightgbm A          | 0.947 [0.935, 0.957] | 0.699 [0.664, 0.736] | 0.742 [0.707, 0.772] | 0.222 [0.115, 0.294] |
| lightgbm B          | 0.947 [0.934, 0.957] | 0.700 [0.664, 0.738] | 0.744 [0.711, 0.774] | 0.230 [0.127, 0.302] |
| region history only | 0.641 [0.607, 0.665] | 0.560 [0.536, 0.585] | 0.280 [0.214, 0.329] | n/a                  |

- Paired B - A, same-region AUC: logreg -0.003 [-0.008, +0.003], lightgbm +0.001 [-0.010, +0.012].
  Other metrics differ by <= 0.009 (logreg TSS +0.006 [+0.001, +0.013], BSS +0.007 [0.000, +0.014]),
  practically negligible, 8 uncorrected comparisons.
- Pre-registered rule: same-region AUC interval not above 0 -> A stays the headline for both.
- History is rare (1.1-2.4% of test slices) but informative when present (event rate 41-51% vs
  1.4-3.0%). Roughly a quarter to a third of positive slices have history (derived from rounded
  values): most events are first flares of an episode.
- Only one simple history variant was tested; no other variants were run.
