"""Typed access to the SWAN-SF multivariate time series (Angryk et al. 2020, CC0).

Each source CSV is tab-separated, one file per HARP, stored under partitionN/.
The eight *_LABEL columns hold JSON flare annotations. They are split into a separate
annotations table so they cannot end up in a feature matrix by accident.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

INTERIM = Path("data/interim/swansf")
FLARE_CLASSES = ("B", "C", "M", "X")
SOURCES = {"noaa": "", "loc": "_LOC"}
COUNT_COLS = [f"{c}FLARE{s}" for s in SOURCES.values() for c in FLARE_CLASSES]
LABEL_COLS = [f"{c}FLARE_LABEL{s}" for s in SOURCES.values() for c in FLARE_CLASSES]
BOOL_COLS = ["SPEI", "IS_TMFI"]
ANNOTATION_COLUMNS = [
    "partition",
    "harpnum",
    "timestamp",
    "source",
    "cls",
    "flare_id",
    "magnitude",
    "noaa_ar",
    "verification",
    "narn_source",
]


def parse_label_cell(cell: object) -> list[dict]:
    """Split one *_LABEL cell into records (several flares are joined by ';')."""
    if cell is None or pd.isna(cell):
        return []
    return [json.loads(piece) for piece in str(cell).split(";") if piece.strip()]


def read_region(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one HARP file. Returns (series without label columns, annotations)."""
    raw = pd.read_csv(path, sep="\t", parse_dates=["Timestamp"])
    harpnum = int(path.stem)
    partition = int(path.parent.name.removeprefix("partition"))

    records = []
    for cls in FLARE_CLASSES:
        for source, suffix in SOURCES.items():
            col = f"{cls}FLARE_LABEL{suffix}"
            hits = raw.loc[raw[col].notna(), ["Timestamp", col]]
            for ts, cell in zip(hits["Timestamp"], hits[col], strict=True):
                for rec in parse_label_cell(cell):
                    records.append(
                        {
                            "partition": partition,
                            "harpnum": harpnum,
                            "timestamp": ts,
                            "source": source,
                            "cls": cls,
                            "flare_id": rec["id"],
                            "magnitude": rec["magnitude"],
                            "noaa_ar": rec.get("NOAA_AR"),
                            "verification": rec.get("verification"),
                            "narn_source": rec.get("narn_source"),
                        }
                    )
    annotations = pd.DataFrame(records, columns=ANNOTATION_COLUMNS)

    series = raw.drop(columns=LABEL_COLS)
    series[BOOL_COLS] = series[BOOL_COLS].astype("boolean")
    series.insert(0, "harpnum", harpnum)
    series.insert(1, "partition", partition)
    return series, annotations


def build_tables(mvts_root: Path, out_dir: Path) -> dict[str, int]:
    """Write one Parquet file per partition plus a single annotations table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_frames: list[pd.DataFrame] = []
    counts: dict[str, int] = {}
    for part_dir in sorted(mvts_root.glob("partition*")):
        frames = []
        for path in sorted(part_dir.glob("*.csv"), key=lambda p: int(p.stem)):
            series, ann = read_region(path)
            frames.append(series)
            if len(ann):
                ann_frames.append(ann)
        part = pd.concat(frames, ignore_index=True)
        part.to_parquet(out_dir / f"{part_dir.name}.parquet", index=False)
        counts[part_dir.name] = len(part)

    ann = pd.concat(ann_frames, ignore_index=True)
    ann["flare_id"] = ann["flare_id"].astype("int64")
    ann["noaa_ar"] = pd.to_numeric(ann["noaa_ar"]).astype("Int64")
    ann.to_parquet(out_dir / "annotations.parquet", index=False)
    return counts


def load_partition(n: int, root: Path = INTERIM) -> pd.DataFrame:
    return pd.read_parquet(root / f"partition{n}.parquet")


def load_annotations(root: Path = INTERIM) -> pd.DataFrame:
    return pd.read_parquet(root / "annotations.parquet")
