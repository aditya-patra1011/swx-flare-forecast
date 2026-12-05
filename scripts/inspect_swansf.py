"""Extract SWAN-SF archives and inspect their structure (no modeling)."""

import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("data/external/swansf")
ARCHIVES = {"addenda.tar.gz": "addenda", "SWAN.tar.gz": "mvts"}
FLAG_COLS = ("XFLARE", "MFLARE", "XFLARE_LOC", "MFLARE_LOC")


def detect_sep(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
    return "\t" if header.count("\t") > header.count(",") else ","


def extract_all() -> None:
    if shutil.disk_usage(ROOT).free < 3_000_000_000:
        sys.exit("Less than 3 GB free; free up disk space before extracting")
    for name, sub in ARCHIVES.items():
        marker = ROOT / f".extracted_{sub}"
        if marker.exists():
            print(f"{name}: already extracted")
            continue
        print(f"{name}: extracting ...")
        with tarfile.open(ROOT / name, "r:gz") as tf:
            tf.extractall(ROOT / sub, filter="data")
        marker.write_text("ok")


def inspect_mvts() -> None:
    base = ROOT / "mvts" / "SWAN"
    files = sorted(base.rglob("*.csv"))
    per_part = Counter(f.parent.name for f in files)
    print(f"\nMVTS files: {len(files)}")
    for part, n in sorted(per_part.items()):
        print(f"  {part}: {n} files")

    sep = detect_sep(files[0])
    print(f"delimiter: {sep!r}")
    sample = pd.read_csv(files[0], sep=sep)
    print(f"\nsample {files[0].name}: shape={sample.shape}")
    print("columns:", list(sample.columns))
    print("dtypes:", sample.dtypes.astype(str).value_counts().to_dict())
    print(sample.head(3).T.to_string())

    time_cols = [c for c in sample.columns if "time" in c.lower() or c.lower() == "date"]
    print("\ntime-like columns:", time_cols)
    if time_cols:
        t = pd.to_datetime(sample[time_cols[0]], errors="coerce")
        print(f"first file span: {t.min()} to {t.max()}, median step: {t.diff().median()}")

    flag_cols = [c for c in FLAG_COLS if c in sample.columns]
    header_layouts: Counter[tuple] = Counter()
    rows_by_part: Counter[str] = Counter()
    files_with_flag: Counter[str] = Counter()
    n_cells = n_null = 0
    for f in files:
        df = pd.read_csv(f, sep=sep)
        header_layouts[tuple(df.columns)] += 1
        rows_by_part[f.parent.name] += len(df)
        n_cells += df.size
        n_null += int(df.isna().sum().sum())
        for c in flag_cols:
            if (pd.to_numeric(df[c], errors="coerce").fillna(0) > 0).any():
                files_with_flag[c] += 1

    print(f"\ndistinct column layouts across all files: {len(header_layouts)}")
    print(f"total rows: {sum(rows_by_part.values())}")
    for part, n in sorted(rows_by_part.items()):
        print(f"  {part}: {n} rows")
    print(f"null cells: {n_null} of {n_cells} ({n_null / n_cells:.2%})")
    print("files with any flare flag > 0:", dict(files_with_flag))


def inspect_addenda() -> None:
    base = ROOT / "addenda"
    for path in sorted(base.rglob("*.csv")):
        sep = detect_sep(path)
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            n_lines = sum(1 for _ in fh)
        head = pd.read_csv(path, sep=sep, nrows=2, encoding_errors="replace")
        print(f"\n{path.relative_to(base)}  lines={n_lines}  sep={sep!r}")
        print("  columns:", list(head.columns))
        if len(head):
            print("  first row:", head.iloc[0].to_dict())


if __name__ == "__main__":
    extract_all()
    inspect_mvts()
    inspect_addenda()
