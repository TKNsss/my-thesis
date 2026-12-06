"""Long-format feature table for XGBoost: one row = (forecast origin t, active cell).

Feature groups (all known at time t; calendar features describe the target slot t+h):
  temporal lags   : y(t), y(t-1) .. y(t-5)
  periodic lags   : y(t+h-48) (same slot yesterday), y(t+h-336) (same slot last week)
  rolling         : mean/std of the last 3 h, mean of the last 24 h
  inflow          : dropoffs in the cell at t, t-1
  spatial         : mean pickups of the 3x3 neighbours at t, t-1; neighbour dropoffs at t
  cell context    : row, col, train mean, KMeans hotspot cluster, historical average of the target slot
  calendar        : hour, slot, weekday, weekend, holiday, special day, rush/night flags of t+h
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.processed import DemandData
from ..evaluation.protocol import DAY, WEEK
from ..models.baselines import historical_average_table
from .calendar import calendar_features

CAL_COLS = ["hour", "slot_of_day", "dow", "is_weekend", "is_holiday", "is_special",
            "is_morning_rush", "is_evening_rush", "is_night"]


def neighbour_mean(x: np.ndarray) -> np.ndarray:
    """Mean of the 8 neighbours of every cell, for x of shape (T, H, W)."""
    T, H, W = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    ones = np.pad(np.ones((H, W)), 1)
    s = np.zeros_like(x, dtype=np.float32)
    n = np.zeros((H, W), dtype=np.float32)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            s += xp[:, 1 + dr:1 + dr + H, 1 + dc:1 + dc + W]
            n += ones[1 + dr:1 + dr + H, 1 + dc:1 + dc + W]
    return s / n


def _rolling_mean(cs: np.ndarray, t: np.ndarray, w: int) -> np.ndarray:
    """Mean over slots [t-w+1, t] using a cumulative sum with a leading zero row."""
    return (cs[t + 1] - cs[t + 1 - w]) / w


@dataclass
class FeatureContext:
    """Everything derived from TRAIN only (no leakage)."""
    cells: np.ndarray            # flat ids of active cells
    ha_table: np.ndarray         # (7, slots_per_day, n_cells)
    cell_mean: np.ndarray        # (n_cells,)
    cell_cluster: np.ndarray     # (n_cells,)
    slots_per_day: int
    special_days: list

    @classmethod
    def build(cls, data: DemandData, slots_per_day: int, special_days, cluster_json: Path | None) -> "FeatureContext":
        cells = data.active_cells
        flat_tr = data.pickups[data.splits["train"]].reshape(len(data.splits["train"]), -1)
        cluster = np.full(data.grid.n_cells, -1)
        if cluster_json is not None and cluster_json.exists():
            m = json.loads(cluster_json.read_text())["cell_to_cluster"]
            for k, v in m.items():
                cluster[int(k)] = v
        return cls(cells=cells, ha_table=historical_average_table(data, slots_per_day),
                   cell_mean=flat_tr.mean(0), cell_cluster=cluster, slots_per_day=slots_per_day,
                   special_days=list(special_days))


class TabularBuilder:
    def __init__(self, data: DemandData, ctx: FeatureContext):
        self.data, self.ctx = data, ctx
        T = len(data.pickups)
        self.P = data.pickups.reshape(T, -1).astype(np.float32)
        self.D = data.tensor[:, 1].reshape(T, -1).astype(np.float32)
        self.NP = neighbour_mean(data.pickups.astype(np.float32)).reshape(T, -1)
        self.ND = neighbour_mean(data.tensor[:, 1].astype(np.float32)).reshape(T, -1)
        self.cs = np.vstack([np.zeros((1, self.P.shape[1]), np.float32), np.cumsum(self.P, axis=0)])
        self.cs2 = np.vstack([np.zeros((1, self.P.shape[1]), np.float32), np.cumsum(self.P ** 2, axis=0)])
        self.cal = calendar_features(data.timestamps, ctx.special_days, ctx.slots_per_day)
        grid_cells = data.grid.cells()
        self.rows = np.array([grid_cells[c]["row"] for c in ctx.cells])
        self.cols = np.array([grid_cells[c]["col"] for c in ctx.cells])

    def build(self, origins: np.ndarray, h: int) -> tuple[pd.DataFrame, np.ndarray]:
        """Features for horizon h at the given origins; returns (X, y) with N*C rows."""
        c = self.ctx.cells
        o = origins
        N, C = len(o), len(c)
        cols: dict[str, np.ndarray] = {}
        for k in range(6):
            cols[f"lag_{k}"] = self.P[o - k][:, c]
        cols["same_slot_yday"] = self.P[o + h - DAY][:, c]
        cols["same_slot_lweek"] = self.P[o + h - WEEK][:, c]
        m6 = _rolling_mean(self.cs, o, 6)[:, c]
        cols["roll_mean_3h"] = m6
        cols["roll_std_3h"] = np.sqrt(np.maximum(_rolling_mean(self.cs2, o, 6)[:, c] - m6 ** 2, 0))
        cols["roll_mean_24h"] = _rolling_mean(self.cs, o, DAY)[:, c]
        cols["drop_0"] = self.D[o][:, c]
        cols["drop_1"] = self.D[o - 1][:, c]
        cols["nb_pick_0"] = self.NP[o][:, c]
        cols["nb_pick_1"] = self.NP[o - 1][:, c]
        cols["nb_drop_0"] = self.ND[o][:, c]

        tgt = o + h
        cal = self.cal.iloc[tgt]
        dow, sod = cal["dow"].to_numpy(), cal["slot_of_day"].to_numpy()
        cols["hist_avg_target"] = self.ctx.ha_table[dow, sod][:, c]    # (N, C)
        for name in CAL_COLS:
            cols[name] = np.repeat(cal[name].to_numpy()[:, None], C, axis=1)
        cols["row"] = np.broadcast_to(self.rows, (N, C))
        cols["col"] = np.broadcast_to(self.cols, (N, C))
        cols["cell_mean"] = np.broadcast_to(self.ctx.cell_mean[c], (N, C))
        cols["cell_cluster"] = np.broadcast_to(self.ctx.cell_cluster[c], (N, C))

        X = pd.DataFrame({k: np.asarray(v, dtype=np.float32).ravel() for k, v in cols.items()})
        y = self.P[tgt][:, c].ravel()
        return X, y
