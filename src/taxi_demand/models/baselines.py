"""Simple reference forecasts. Any ML model must beat these to be useful."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.processed import DemandData
from ..evaluation.protocol import DAY, WEEK


def _flat(data: DemandData) -> np.ndarray:
    return data.pickups.reshape(len(data.pickups), -1).astype(np.float32)


def naive(data: DemandData, origins: np.ndarray, horizon: int, cells: np.ndarray) -> np.ndarray:
    """ŷ(t+h) = y(t)."""
    last = _flat(data)[origins][:, cells]
    return np.repeat(last[:, None, :], horizon, axis=1)


def seasonal_naive(data: DemandData, origins: np.ndarray, horizon: int, cells: np.ndarray, period: int = WEEK) -> np.ndarray:
    """ŷ(t+h) = y(t+h-period)  (period = 1 day or 1 week)."""
    flat = _flat(data)
    steps = origins[:, None] + np.arange(1, horizon + 1)[None, :] - period
    return flat[steps][:, :, cells]


def historical_average_table(data: DemandData, slots_per_day: int) -> np.ndarray:
    """Mean pickups for each (weekday, slot-of-day, cell) on TRAIN only -> (7, slots_per_day, n_cells)."""
    tr = data.splits["train"]
    ts = data.timestamps[tr]
    dow = ts.dayofweek.to_numpy()
    sod = ((ts.hour * 60 + ts.minute) * slots_per_day // 1440).to_numpy()
    flat = _flat(data)[tr]
    table = np.zeros((7, slots_per_day, flat.shape[1]), dtype=np.float32)
    df = pd.DataFrame({"k": dow * slots_per_day + sod})
    for k, rows in df.groupby("k").indices.items():
        table[k // slots_per_day, k % slots_per_day] = flat[rows].mean(axis=0)
    return table


def historical_average(data: DemandData, origins: np.ndarray, horizon: int, cells: np.ndarray,
                       table: np.ndarray, slots_per_day: int) -> np.ndarray:
    steps = origins[:, None] + np.arange(1, horizon + 1)[None, :]
    ts = data.timestamps[steps.ravel()]
    dow = ts.dayofweek.to_numpy()
    sod = ((ts.hour * 60 + ts.minute) * slots_per_day // 1440).to_numpy()
    return table[dow, sod][:, cells].reshape(len(origins), horizon, len(cells))


BASELINES = {
    "naive": lambda d, o, h, c, **kw: naive(d, o, h, c),
    "seasonal_day": lambda d, o, h, c, **kw: seasonal_naive(d, o, h, c, DAY),
    "seasonal_week": lambda d, o, h, c, **kw: seasonal_naive(d, o, h, c, WEEK),
    "hist_avg": lambda d, o, h, c, table, slots_per_day, **kw: historical_average(d, o, h, c, table, slots_per_day),
}
