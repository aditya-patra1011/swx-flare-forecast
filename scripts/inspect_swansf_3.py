"""Third-pass SWAN-SF checks: XR_MAX window alignment, label coverage, partition leakage."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/external/swansf")
MVTS = ROOT / "mvts" / "SWAN"
ADD = ROOT / "addenda"
CLASSES = ("M", "X")
SOURCES = (("", "noaa"), ("_LOC", "loc"))
VERIFIED = {"Primary", "Secondary"}
SAMPLE_EVERY = 20


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", parse_dates=["Timestamp"])


def parse_cell(cell: str) -> list[dict]:
    records = []
    for piece in str(cell).split(";"):
        piece = piece.strip()
        if not piece:
            continue
        try:
            records.append(json.loads(piece))
        except json.JSONDecodeError:
            records.append({"parse_error": piece[:60]})
    return records


def as_bool(col: pd.Series) -> pd.Series:
    mapping = {True: True, False: False, "True": True, "False": False}
    return col.map(mapping).fillna(False).astype(bool)


def collect() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    labels: list[dict] = []
    samples: list[pd.DataFrame] = []
    spans: dict[str, list[pd.Timestamp]] = {}
    for i, path in enumerate(sorted(MVTS.rglob("*.csv"))):
        df = read(path)
        part, harp = path.parent.name, int(path.stem)
        span = spans.setdefault(part, [df["Timestamp"].min(), df["Timestamp"].max()])
        span[0] = min(span[0], df["Timestamp"].min())
        span[1] = max(span[1], df["Timestamp"].max())
        for cls in CLASSES:
            for suffix, source in SOURCES:
                col = f"{cls}FLARE_LABEL{suffix}"
                sub = df.loc[df[col].notna(), ["Timestamp", col]]
                for ts, cell in zip(sub["Timestamp"], sub[col], strict=True):
                    for rec in parse_cell(cell):
                        labels.append(
                            {
                                "partition": part,
                                "harpnum": harp,
                                "timestamp": ts,
                                "source": source,
                                "cls": cls,
                                "id": rec.get("id"),
                                "magnitude": rec.get("magnitude"),
                                "verification": rec.get("verification"),
                            }
                        )
        if i % SAMPLE_EVERY == 0:
            samples.append(df.loc[df["XR_QUAL"] == 12, ["Timestamp", "XR_MAX"]])
    return pd.DataFrame(labels), pd.concat(samples, ignore_index=True), spans


def load_xrs() -> pd.Series:
    x = pd.read_csv(ADD / "XRS_data" / "fixed_all_xrs_Jun19.csv", parse_dates=["Timestamp"])
    s = x.drop_duplicates("Timestamp").set_index("Timestamp")["B_AVG"].sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1min"))
    return s.where(s > 0)


def check_xr_alignment(samples: pd.DataFrame, xrs: pd.Series) -> None:
    trailing = xrs.rolling(12, min_periods=1).max()
    xr = samples["XR_MAX"].to_numpy()
    print("XR_MAX WINDOW ALIGNMENT (b = minutes after the timestamp the window reaches)")
    for b in range(12):
        ref = trailing.shift(-b).reindex(samples["Timestamp"]).to_numpy()
        valid = ~np.isnan(ref) & (xr > 0)
        rate = np.isclose(xr[valid], ref[valid], rtol=1e-6, atol=0).mean()
        print(f"  b={b:2d}: exact-match rate {rate:.4f} (n={int(valid.sum())})")


def load_flares() -> pd.DataFrame:
    g = pd.read_csv(
        ADD / "integrated_flare_data" / "goes_flares_integrated.csv",
        parse_dates=["peak_time"],
    )
    g["cls"] = g["goes_class"].astype(str).str[0]
    g["verified"] = as_bool(g["primary_verified"]) | as_bool(g["secondary_verified"])
    return g


def coverage(labels: pd.DataFrame, flares: pd.DataFrame) -> None:
    merged = labels.merge(
        flares[["flare_id", "goes_class"]], left_on="id", right_on="flare_id", how="left"
    )
    print("\nLABEL ID MAPPING")
    print(f"  label records: {len(merged)}")
    print(f"  id found in flare list: {merged['flare_id'].notna().mean():.4f}")
    print(
        f"  magnitude equals list class: {(merged['magnitude'] == merged['goes_class']).mean():.4f}"
    )

    for cls in CLASSES:
        fl = flares[flares["cls"] == cls]
        ver_ids = set(fl.loc[fl["verified"], "flare_id"])
        sub = labels[labels["cls"] == cls]
        print(f"\n{cls}-CLASS: {len(fl)} in list, {len(ver_ids)} verified")
        for source in ("noaa", "loc"):
            ids = set(sub.loc[sub["source"] == source, "id"].dropna().astype(int))
            print(
                f"  {source}: {len(ids)} distinct ids, {len(ids & ver_ids)} of the verified covered"
            )
        union = set(sub["id"].dropna().astype(int))
        missing = fl[fl["verified"] & ~fl["flare_id"].isin(union)]
        print(f"  verified flares in no file: {len(missing)}")
        if len(missing):
            cols = ["flare_id", "goes_class", "peak_time", "fl_lon", "fl_lat", "noaa_active_region"]
            print(missing[cols].head(15).to_string(index=False))
        masks = (
            ("any", sub["verification"].notna()),
            ("verified", sub["verification"].isin(VERIFIED)),
        )
        for name, mask in masks:
            s = sub[mask]
            by = {src: s.loc[s["source"] == src, "harpnum"].nunique() for src in ("noaa", "loc")}
            print(
                f"  files with {name} {cls} flare: noaa={by['noaa']} loc={by['loc']} "
                f"union={s['harpnum'].nunique()}"
            )


def leakage(labels: pd.DataFrame, flares: pd.DataFrame, spans: dict) -> None:
    print("\nDISTINCT FLARE IDS PER PARTITION (noaa and loc labels combined)")
    for part, g in labels.groupby("partition"):
        m = g.loc[g["cls"] == "M", "id"].nunique()
        x = g.loc[g["cls"] == "X", "id"].nunique()
        print(f"  {part}: M={m} X={x}")
    per_id = labels.dropna(subset=["id"]).groupby("id")["partition"].nunique()
    shared = per_id[per_id > 1]
    print(f"flare ids labeled in more than one partition: {len(shared)}")
    if len(shared):
        ex = labels[labels["id"].isin(shared.index[:8])].groupby("id")["partition"].unique()
        print(ex.to_string())

    print("\nPARTITION OVERLAPS")
    parts = sorted(spans)
    for a, b in zip(parts, parts[1:], strict=False):
        lo, hi = spans[b][0], spans[a][1]
        days = (hi - lo) / pd.Timedelta(days=1)
        inside = flares[flares["cls"].isin(CLASSES) & flares["peak_time"].between(lo, hi)]
        print(
            f"  {a}/{b}: {lo} to {hi} ({days:.1f} days); M/X flares peaking inside: {len(inside)}"
        )


if __name__ == "__main__":
    labels, samples, spans = collect()
    labels["id"] = pd.to_numeric(labels["id"], errors="coerce")
    flares = load_flares()
    check_xr_alignment(samples, load_xrs())
    coverage(labels, flares)
    leakage(labels, flares, spans)
