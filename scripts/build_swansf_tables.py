"""Convert extracted SWAN-SF CSVs into typed Parquet tables under data/interim/."""

from pathlib import Path

from swx.data.swansf import INTERIM, build_tables

SRC = Path("data/external/swansf/mvts/SWAN")

if __name__ == "__main__":
    counts = build_tables(SRC, INTERIM)
    for name, rows in counts.items():
        print(f"{name}: {rows} rows")
    print(f"total: {sum(counts.values())} rows -> {INTERIM}")
