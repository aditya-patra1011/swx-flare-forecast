"""Split an AUC into same-region pairs and cross-region pairs.

AUC counts (event, non-event) pairs in which the event gets the higher score. Some pairs come
from the same active region (this is "when does this region flare?"); most come from different
regions ("which regions flare?"). A score that only recognises big, flare-prone regions has a
high cross-region AUC and a same-region AUC near 0.5.

    overall pairs = same-region pairs + cross-region pairs
    overall wins  = same-region wins  + cross-region wins   (ties count half)

Only regions that contain both events and non-events have same-region pairs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from swx.eval.metrics import rank_auc


def auc_decomposition(score, y, groups) -> dict[str, float]:
    frame = pd.DataFrame(
        {"score": np.asarray(score, dtype="float64"), "y": np.asarray(y, dtype=bool)}
    )
    frame["group"] = np.asarray(groups)
    frame = frame[frame["score"].notna()].reset_index(drop=True)
    n_pos = int(frame["y"].sum())
    n_neg = int((~frame["y"]).sum())
    if n_pos == 0 or n_neg == 0:
        nan = float("nan")
        return {
            "auc": nan,
            "auc_within": nan,
            "auc_between": nan,
            "within_share": nan,
            "mixed_regions": 0,
            "event_regions": 0,
        }
    overall = rank_auc(frame["score"], frame["y"])
    total_pairs = n_pos * n_neg

    within_wins = 0.0
    within_pairs = 0.0
    mixed = 0
    for _, g in frame.groupby("group", sort=False):
        pos = int(g["y"].sum())
        neg = len(g) - pos
        if pos and neg:
            pairs = pos * neg
            within_wins += rank_auc(g["score"], g["y"]) * pairs
            within_pairs += pairs
            mixed += 1
    between_pairs = total_pairs - within_pairs
    return {
        "auc": overall,
        "auc_within": within_wins / within_pairs if within_pairs > 0 else float("nan"),
        "auc_between": (overall * total_pairs - within_wins) / between_pairs
        if between_pairs > 0
        else float("nan"),
        "within_share": within_pairs / total_pairs,
        "mixed_regions": mixed,
        "event_regions": int(frame.loc[frame["y"], "group"].nunique()),
    }
