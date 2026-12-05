import json
from pathlib import Path

import pandas as pd
import pytest

from swx.data.swansf import (
    COUNT_COLS,
    INTERIM,
    LABEL_COLS,
    load_annotations,
    load_partition,
    parse_label_cell,
    read_region,
)

TWO_FLARES = (
    '{"magnitude": "X2.1", "id": 2382, "NOAA_AR": 11283, "narn_source": "GOES", '
    '"verification": "Primary"};{"magnitude": "X2.1", "id": 2383, "NOAA_AR": 11283, '
    '"narn_source": "GOES", "verification": "Primary"}'
)
M_FLARE = {
    "magnitude": "M4.3",
    "id": 2738,
    "NOAA_AR": 11339,
    "narn_source": "GOES",
    "verification": "Primary",
}

GOLDEN_ROWS = {1: 585_047, 2: 756_600, 3: 336_575, 4: 407_795, 5: 793_641}
GOLDEN_HARPS = {1: 805, 2: 1045, 3: 474, 4: 565, 5: 1209}
GOLDEN_FLARES = {1: (139, 13), 2: (152, 8), 3: (143, 10), 4: (143, 13), 5: (133, 4)}  # (M, X)

needs_data = pytest.mark.skipif(
    not (INTERIM / "annotations.parquet").exists(),
    reason="run scripts/build_swansf_tables.py first",
)


def write_region(tmp_path: Path, partition: int, harp: int) -> Path:
    n = 4
    df = pd.DataFrame(
        {
            "Timestamp": pd.date_range("2012-01-01", periods=n, freq="12min"),
            "TOTUSJH": [1.0, 2.0, None, 4.0],
            "XR_MAX": [1e-7] * n,
            "XR_QUAL": [12] * n,
            "SPEI": [False] * n,
            "IS_TMFI": [True] * n,
        }
    )
    for col in COUNT_COLS:
        df[col] = 0.0
    for col in LABEL_COLS:
        df[col] = None
    df.loc[2, "MFLARE"] = 1.0
    df.loc[2, "MFLARE_LABEL"] = json.dumps(M_FLARE)
    folder = tmp_path / f"partition{partition}"
    folder.mkdir()
    path = folder / f"{harp}.csv"
    df.to_csv(path, sep="\t", index=False)
    return path


def test_parse_label_cell_handles_multiple_records_and_missing():
    recs = parse_label_cell(TWO_FLARES)
    assert [r["id"] for r in recs] == [2382, 2383]
    assert parse_label_cell(float("nan")) == []
    assert parse_label_cell(None) == []


def test_read_region_splits_labels_from_features(tmp_path):
    series, ann = read_region(write_region(tmp_path, partition=3, harp=4539))
    assert not set(LABEL_COLS) & set(series.columns)
    assert len(series) == 4
    assert series["partition"].eq(3).all()
    assert series["harpnum"].eq(4539).all()
    assert len(ann) == 1
    row = ann.iloc[0]
    assert (row["cls"], row["source"], row["flare_id"], row["magnitude"]) == (
        "M",
        "noaa",
        2738,
        "M4.3",
    )
    assert row["timestamp"] == series.loc[2, "Timestamp"]


def test_missing_label_column_is_an_error(tmp_path):
    path = write_region(tmp_path, partition=1, harp=1)
    pd.read_csv(path, sep="\t").drop(columns=["XFLARE_LABEL"]).to_csv(path, sep="\t", index=False)
    with pytest.raises(KeyError):
        read_region(path)


@pytest.mark.data
@needs_data
def test_partition_sizes_match_inspection():
    for n, rows in GOLDEN_ROWS.items():
        df = load_partition(n)
        assert len(df) == rows
        assert df["harpnum"].nunique() == GOLDEN_HARPS[n]


@pytest.mark.data
@needs_data
def test_flare_annotations_match_inspection():
    ann = load_annotations()
    big = ann[ann["cls"].isin(["M", "X"])]
    assert len(big) == 1485
    for n, (m, x) in GOLDEN_FLARES.items():
        part = big[big["partition"] == n]
        assert part.loc[part["cls"] == "M", "flare_id"].nunique() == m
        assert part.loc[part["cls"] == "X", "flare_id"].nunique() == x
    assert big.groupby("flare_id")["partition"].nunique().max() == 1
