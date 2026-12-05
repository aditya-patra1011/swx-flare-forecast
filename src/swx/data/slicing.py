"""Slice SWAN-SF region series into labeled forecast instances (an index, not a copy).

Windows are half-open. For a slice starting at t:
    observation  [t, t + obs)
    prediction   [t + obs + latency, t + obs + latency + pred)
A flare belongs to a window when its annotation timestamp (the MVTS timestamp closest to the
flare peak) falls inside it. Labels use only the prediction window; flare counts in the
observation window are kept separately as flare-history information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAG_COLS = [
    "TOTUSJH",
    "TOTBSQ",
    "TOTPOT",
    "TOTUSJZ",
    "ABSNJZH",
    "SAVNCPP",
    "USFLUX",
    "TOTFZ",
    "MEANPOT",
    "EPSZ",
    "MEANSHR",
    "SHRGT45",
    "MEANGAM",
    "MEANGBT",
    "MEANGBZ",
    "MEANGBH",
    "MEANJZH",
    "TOTFY",
    "MEANJZD",
    "MEANALP",
    "TOTFX",
    "EPSY",
    "EPSX",
    "R_VALUE",
]
CLASSES = ("B", "C", "M", "X")
LABELS = ["N", "B", "C", "M", "X"]
RANK = {label: i for i, label in enumerate(LABELS)}
CADENCE = np.timedelta64(12, "m")
VALID_SOURCES = ("union", "noaa", "loc")
NO_EMBARGO = pd.Timedelta(0)
EMPTY_EVENTS = pd.DataFrame(
    {"cls": pd.Series(dtype="object"), "timestamp": pd.Series(dtype="datetime64[ns]")}
)


@dataclass(frozen=True)
class SliceConfig:
    obs: pd.Timedelta = pd.Timedelta(hours=12)
    latency: pd.Timedelta = pd.Timedelta(0)
    pred: pd.Timedelta = pd.Timedelta(hours=24)
    step: pd.Timedelta = pd.Timedelta(hours=1)
    source: str = "union"
    require_full_prediction: bool = True

    def __post_init__(self) -> None:
        zero = pd.Timedelta(0)
        if self.obs <= zero or self.pred <= zero or self.step <= zero:
            raise ValueError("obs, pred and step must be positive")
        if self.latency < zero:
            raise ValueError("latency must be non-negative")
        if self.source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got {self.source!r}")


def select_events(annotations: pd.DataFrame, source: str = "union") -> pd.DataFrame:
    """One row per (harpnum, flare): the earliest annotation timestamp across sources."""
    if source not in VALID_SOURCES:
        raise ValueError(f"source must be one of {VALID_SOURCES}, got {source!r}")
    ann = annotations if source == "union" else annotations[annotations["source"] == source]
    return ann.groupby(["harpnum", "flare_id", "cls"], as_index=False)["timestamp"].min()


def _event_times(events: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for cls in CLASSES:
        times = events.loc[events["cls"] == cls, "timestamp"]
        out[cls] = np.sort(times.to_numpy(dtype="datetime64[ns]"))
    return out


def slice_region(region: pd.DataFrame, events: pd.DataFrame, cfg: SliceConfig) -> pd.DataFrame:
    times = region["Timestamp"].to_numpy(dtype="datetime64[ns]")
    if len(times) == 0:
        return pd.DataFrame()
    if len(times) > 1 and not (np.diff(times) > np.timedelta64(0, "ns")).all():
        raise ValueError("timestamps must be strictly increasing within a region")

    obs, lat, pred, step = (x.to_timedelta64() for x in (cfg.obs, cfg.latency, cfg.pred, cfg.step))
    room = (times[-1] + CADENCE) - times[0]
    need = obs + lat + pred if cfg.require_full_prediction else obs
    if room < need:
        return pd.DataFrame()
    n = int((room - need) // step) + 1

    starts = times[0] + np.arange(n) * step
    obs_end = starts + obs
    pred_start = obs_end + lat
    pred_end = pred_start + pred

    lo = np.searchsorted(times, starts, side="left")
    hi = np.searchsorted(times, obs_end, side="left")
    row_ok = region[MAG_COLS].notna().all(axis=1).to_numpy()
    tmfi = region["IS_TMFI"].fillna(False).to_numpy(dtype=bool)
    cum_ok = np.concatenate([[0], np.cumsum(row_ok)])
    cum_tm = np.concatenate([[0], np.cumsum(tmfi)])

    out = pd.DataFrame(
        {
            "harpnum": np.full(n, int(region["harpnum"].iloc[0]), dtype="int64"),
            "partition": np.full(n, int(region["partition"].iloc[0]), dtype="int64"),
            "start": starts,
            "obs_end": obs_end,
            "pred_start": pred_start,
            "pred_end": pred_end,
            "n_obs": hi - lo,
            "n_obs_ok": cum_ok[hi] - cum_ok[lo],
            "n_obs_tmfi": cum_tm[hi] - cum_tm[lo],
        }
    )

    rank = np.zeros(n, dtype="int64")
    ev = _event_times(events)
    for cls in CLASSES:
        in_pred = np.searchsorted(ev[cls], pred_end, "left") - np.searchsorted(
            ev[cls], pred_start, "left"
        )
        in_obs = np.searchsorted(ev[cls], obs_end, "left") - np.searchsorted(
            ev[cls], starts, "left"
        )
        out[f"pred_n_{cls}"] = in_pred
        out[f"obs_n_{cls}"] = in_obs
        rank = np.where(in_pred > 0, np.maximum(rank, RANK[cls]), rank)
    out["label"] = pd.Categorical.from_codes(rank, categories=LABELS, ordered=True)
    out["y"] = rank >= RANK["M"]
    return out


def make_slices(
    part: pd.DataFrame, events: pd.DataFrame, cfg: SliceConfig | None = None
) -> pd.DataFrame:
    """Slice every region of a partition table. Events: output of select_events."""
    cfg = cfg or SliceConfig()
    events_by_harp = {h: g for h, g in events.groupby("harpnum")}
    frames = []
    for harp, region in part.groupby("harpnum", sort=True):
        sliced = slice_region(region, events_by_harp.get(harp, EMPTY_EVENTS), cfg)
        if len(sliced):
            frames.append(sliced)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class Split:
    test_partition: int
    train: np.ndarray  # integer positions into the slices table
    test: np.ndarray
    n_purged: int
    n_purged_positive: int
    test_start: pd.Timestamp


def forward_chain_splits(slices: pd.DataFrame, embargo: pd.Timedelta = NO_EMBARGO) -> list[Split]:
    """Train on partitions < k, test on k. Train slices must end before test starts.

    A training slice is purged when its prediction window (plus the embargo) ends after the
    first timestamp of the test partition. Positions refer to slices with a default RangeIndex.
    """
    part = slices["partition"].to_numpy()
    start = slices["start"].to_numpy(dtype="datetime64[ns]")
    pred_end = slices["pred_end"].to_numpy(dtype="datetime64[ns]")
    positive = slices["y"].to_numpy(dtype=bool)
    emb = embargo.to_timedelta64()

    splits = []
    for k in sorted(np.unique(part))[1:]:
        test_mask = part == k
        test_start = start[test_mask].min()
        earlier = part < k
        safe = pred_end + emb <= test_start
        purged = earlier & ~safe
        splits.append(
            Split(
                test_partition=int(k),
                train=np.flatnonzero(earlier & safe),
                test=np.flatnonzero(test_mask),
                n_purged=int(purged.sum()),
                n_purged_positive=int((purged & positive).sum()),
                test_start=pd.Timestamp(test_start),
            )
        )
    return splits
