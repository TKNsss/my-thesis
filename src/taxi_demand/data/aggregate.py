"""Aggregate trips into a dense demand tensor (T, C, H, W).

Channel 0 = pickups starting in the cell during the slot (the forecast target),
channel 1 = dropoffs ending in the cell during the slot (taxi inflow).
Zeros are real demand: nothing is imputed or smoothed here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .grid import Grid

PICKUP, DROPOFF = 0, 1


def slot_timestamps(start: str, end: str, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq=freq, inclusive="left")


def slot_index(times: pd.Series, start: pd.Timestamp, slot_minutes: int) -> np.ndarray:
    return ((times - start).dt.total_seconds() // (slot_minutes * 60)).astype(np.int64).to_numpy()


def build_demand_tensor(trips: pd.DataFrame, grid: Grid, timestamps: pd.DatetimeIndex, slot_minutes: int) -> np.ndarray:
    T = len(timestamps)
    start = timestamps[0]
    tensor = np.zeros((T, 2, grid.rows, grid.cols), dtype=np.int32)
    for ch, prefix, time_col in ((PICKUP, "pickup", "pickup_datetime"), (DROPOFF, "dropoff", "dropoff_datetime")):
        cell = trips[f"{prefix}_cell"].to_numpy()
        t = slot_index(trips[time_col], start, slot_minutes)
        ok = (cell >= 0) & (t >= 0) & (t < T)
        flat = t[ok] * grid.n_cells + cell[ok]
        counts = np.bincount(flat, minlength=T * grid.n_cells)
        tensor[:, ch] = counts.reshape(T, grid.rows, grid.cols)
    return tensor
