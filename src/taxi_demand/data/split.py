"""Chronological train / val / test split by date."""
from __future__ import annotations

import numpy as np
import pandas as pd


def split_slots(timestamps: pd.DatetimeIndex, train_end: str, val_end: str) -> dict[str, np.ndarray]:
    ts = pd.DatetimeIndex(timestamps)
    idx = np.arange(len(ts))
    train = idx[ts < pd.Timestamp(train_end)]
    val = idx[(ts >= pd.Timestamp(train_end)) & (ts < pd.Timestamp(val_end))]
    test = idx[ts >= pd.Timestamp(val_end)]
    return {"train": train, "val": val, "test": test}
