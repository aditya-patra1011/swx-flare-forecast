"""Feature sets for the pre-registered flare-history ablation.

Variant A is the "both" set (X-ray plus magnetic features). Variant B adds the counts of M-class
and X-class flares annotated on the region inside the 12-hour observation window.

B- and C-class counts are left out on purpose: small flares are missed when activity is high, so
their counts would let a model learn the instrument's changing sensitivity. Prediction-window
counts (pred_n_*) are labels and can never be features.
"""

from __future__ import annotations

import pandas as pd

from swx.models.baselines import FEATURE_SETS

HISTORY_COLS = ["obs_n_M", "obs_n_X"]
VARIANTS: dict[str, list[str]] = {
    "A": list(FEATURE_SETS["both"]),
    "B": list(FEATURE_SETS["both"]) + HISTORY_COLS,
}


def assert_history_is_causal(slices: pd.DataFrame) -> None:
    """The observation window must end no later than the prediction window starts."""
    if not (slices["obs_end"] <= slices["pred_start"]).all():
        raise ValueError("an observation window ends after its prediction window starts")


def assemble_with_history(features: pd.DataFrame, slices: pd.DataFrame) -> pd.DataFrame:
    """Variant B inputs: the "both" features plus the M and X history counts, as floats."""
    if len(features) != len(slices):
        raise ValueError(f"features have {len(features)} rows, slices have {len(slices)}")
    missing = [c for c in HISTORY_COLS if c not in slices.columns]
    if missing:
        raise ValueError(f"slices lack the history columns {missing}")
    assert_history_is_causal(slices)
    history = slices[HISTORY_COLS].reset_index(drop=True).astype("float64")
    base = features[FEATURE_SETS["both"]].reset_index(drop=True)
    return pd.concat([base, history], axis=1)[VARIANTS["B"]]
