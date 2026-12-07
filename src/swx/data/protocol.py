"""Evaluation protocol: which SWAN-SF partitions may be used for development, which is locked.

Partition 5 (2015-03 to 2019-01) is the locked final test set. All development (fitting,
tuning, feature and model selection) uses forward-chaining splits whose test partitions are
2, 3 and 4. Partition 5 labels must not influence any decision until the protocol is frozen
in docs/protocol.md and `final_split(..., protocol_frozen=True)` is called deliberately.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from swx.data.slicing import NO_EMBARGO, Split, forward_chain_splits

LOCKED_PARTITION = 5
DEV_TEST_PARTITIONS = (2, 3, 4)


def assert_no_locked_partition(df: pd.DataFrame) -> None:
    """Call at the top of any tuning or selection code that receives a slice table."""
    if (df["partition"] == LOCKED_PARTITION).any():
        raise ValueError(
            f"partition {LOCKED_PARTITION} is the locked final test set and must not be used "
            "for development"
        )


def development_splits(slices: pd.DataFrame, embargo: pd.Timedelta = NO_EMBARGO) -> list[Split]:
    """Forward-chaining splits testing on partitions 2, 3, 4. Positions index `slices`."""
    keep = np.flatnonzero((slices["partition"] != LOCKED_PARTITION).to_numpy())
    dev = slices.iloc[keep].reset_index(drop=True)
    out = []
    for sp in forward_chain_splits(dev, embargo):
        if sp.test_partition in DEV_TEST_PARTITIONS:
            out.append(replace(sp, train=keep[sp.train], test=keep[sp.test]))
    return out


def final_split(
    slices: pd.DataFrame, protocol_frozen: bool = False, embargo: pd.Timedelta = NO_EMBARGO
) -> Split:
    """The one split that tests on the locked partition. Refuses unless explicitly unlocked."""
    if not protocol_frozen:
        raise PermissionError(
            f"partition {LOCKED_PARTITION} is locked. Freeze docs/protocol.md first, then pass "
            "protocol_frozen=True once."
        )
    for sp in forward_chain_splits(slices, embargo):
        if sp.test_partition == LOCKED_PARTITION:
            return sp
    raise ValueError(f"no slices found for partition {LOCKED_PARTITION}")
