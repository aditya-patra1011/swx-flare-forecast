# Data notes

## SWPC GOES X-ray feed (primary, satellite 18 as of 2026-12-03)

- Two bands per minute: 0.05-0.4nm (short) and 0.1-0.8nm (long).
- `flux` = `observed_flux` - `electron_correlation` (verified on 716 rows, 2026-12-03 sample, tolerance judged related to `electron_correlation`)
- `electron_contamination` (sic) was True for 332/358 short-band rows and 0/358 long-band rows in the 6-hour sample. Single window only: measure on the archive before relying on it
- Flare labels use the long band, which was uncontaminated in this sample.
- Open question: choose `flux` vs `observed_flux` for short-band features
