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
