"""Second-pass SWAN-SF checks: partition chronology, nulls, label columns, published counts."""

from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("data/external/swansf")
MVTS = ROOT / "mvts" / "SWAN"
ADD = ROOT / "addenda"
LABEL_COLS = [
    "BFLARE_LABEL",
    "CFLARE_LABEL",
    "MFLARE_LABEL",
    "XFLARE_LABEL",
    "BFLARE_LABEL_LOC",
    "CFLARE_LABEL_LOC",
    "MFLARE_LABEL_LOC",
    "XFLARE_LABEL_LOC",
]


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", parse_dates=["Timestamp"])


def load_xrs_reference() -> pd.Series:
    x = pd.read_csv(ADD / "XRS_data" / "fixed_all_xrs_Jun19.csv", parse_dates=["Timestamp"])
    s = x.set_index("Timestamp")["B_AVG"].sort_index()
    print(f"XRS file: {len(s)} rows, {s.index.min()} to {s.index.max()}")
    print(f"  NaN: {int(s.isna().sum())}, non-positive: {int((s <= 0).sum())}, min: {s.min()}")
    s = s[~s.index.duplicated()]
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1min"))
    s = s.where(s > 0)
    # approximate "max over the 12-minute interval centered on the timestamp"
    return s.rolling(12, center=True, min_periods=1).max()


def as_bool(col: pd.Series) -> pd.Series:
    mapping = {True: True, False: False, "True": True, "False": False}
    return col.map(mapping).fillna(False).astype(bool)


def scan_mvts(xr_ref: pd.Series) -> None:
    files = sorted(MVTS.rglob("*.csv"))
    spans: dict[str, list[pd.Timestamp]] = {}
    nulls = pd.Series(dtype="float64")
    rows = 0
    files_flag: Counter[str] = Counter()
    events: Counter[str] = Counter()
    label_vals: dict[str, Counter[str]] = {c: Counter() for c in LABEL_COLS}
    q12 = zero_q12 = 0
    samples: list[pd.DataFrame] = []

    for i, path in enumerate(files):
        df = read(path)
        part = path.parent.name
        lo, hi = df["Timestamp"].min(), df["Timestamp"].max()
        span = spans.setdefault(part, [lo, hi])
        span[0], span[1] = min(span[0], lo), max(span[1], hi)
        nulls = nulls.add(df.isna().sum(), fill_value=0)
        rows += len(df)

        for cls in "XM":
            a = df[f"{cls}FLARE"].fillna(0)
            b = df[f"{cls}FLARE_LOC"].fillna(0)
            events[f"{cls}_noaa_sum"] += int(a.sum())
            events[f"{cls}_loc_sum"] += int(b.sum())
            has_a, has_b = bool((a > 0).any()), bool((b > 0).any())
            files_flag[f"{cls}_noaa"] += has_a
            files_flag[f"{cls}_loc"] += has_b
            files_flag[f"{cls}_union"] += has_a or has_b
            files_flag[f"{cls}_both"] += has_a and has_b

        for c in LABEL_COLS:
            label_vals[c].update(df[c].dropna().astype(str).unique()[:5])

        ok = df[df["XR_QUAL"] == 12]
        q12 += len(ok)
        zero_q12 += int((ok["XR_MAX"] == 0).sum())
        if i % 100 == 0:
            ref = xr_ref.reindex(df["Timestamp"]).to_numpy()
            samples.append(df.assign(ref=ref)[["XR_MAX", "XR_QUAL", "ref"]])

    print("\nPARTITION TIME SPANS")
    for part, (lo, hi) in sorted(spans.items()):
        print(f"  {part}: {lo} to {hi}")

    print("\nNULL RATE BY COLUMN (top 15)")
    rate = (nulls / rows).sort_values(ascending=False)
    print(rate.head(15).round(4).to_string())
    non_label = rate.drop([c for c in LABEL_COLS if c in rate.index])
    print(f"mean null rate excluding label columns: {non_label.mean():.2%}")

    print("\nLABEL COLUMN SAMPLE VALUES")
    for c, cnt in label_vals.items():
        print(f"  {c}: {list(cnt.items())[:8]}")

    print("\nFILES CONTAINING FLARES (paper: X=27, M=178)")
    for k in sorted(files_flag):
        print(f"  {k}: {files_flag[k]}")
    print("SUM OF FLARE COUNTS ACROSS ALL ROWS")
    for k in sorted(events):
        print(f"  {k}: {events[k]}")

    print("\nXR_MAX")
    print(f"  rows with XR_QUAL==12: {q12}, of which XR_MAX==0: {zero_q12} ({zero_q12 / q12:.2%})")
    s = pd.concat(samples)
    s = s[(s["XR_QUAL"] == 12) & s["ref"].notna()]
    pos = s[s["XR_MAX"] > 0]
    ratio = pos["XR_MAX"] / pos["ref"]
    print(
        f"  sampled rows with reference: {len(s)}, zero XR_MAX but ref>0: {int((s['XR_MAX'] == 0).sum())}"
    )
    print(
        f"  XR_MAX / reference ratio quantiles (5,25,50,75,95): "
        f"{ratio.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()}"
    )


def check_flare_list() -> None:
    g = pd.read_csv(ADD / "integrated_flare_data" / "goes_flares_integrated.csv")
    cls = g["goes_class"].astype(str).str[0]
    verified = as_bool(g["primary_verified"]) | as_bool(g["secondary_verified"])
    print("\nGOES FLARE LIST (paper: X 50, M 742, C 7754, B 5817, A 38; total 14401)")
    print("  all:", cls.value_counts().sort_index().to_dict(), "total", len(g))
    print("PRIMARY OR SECONDARY VERIFIED (paper: X 50, M 730, C 7556, A+B 5305)")
    print("  verified:", cls[verified].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    scan_mvts(load_xrs_reference())
    check_flare_list()
