"""Common forecasting protocol shared by every model.

A *forecast origin* t is the last observed 30-min slot. Every model predicts
pickups for slots t+1 .. t+H in every active cell. All models are scored on the
same origins, the same cells and in real trip counts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..data.processed import DemandData

WEEK = 336   # slots in one week at 30 min
DAY = 48


def split_origins(data: DemandData, split: str, horizon: int, min_history: int = WEEK) -> np.ndarray:
    """Origins whose targets t+1..t+H all fall inside ``split`` and whose history is long enough."""
    idx = data.splits[split]
    first, last = int(idx[0]), int(idx[-1])
    origins = np.arange(first - 1, last - horizon + 1)
    return origins[origins >= min_history]


def targets(data: DemandData, origins: np.ndarray, horizon: int, cells: np.ndarray) -> np.ndarray:
    """True pickups, shape (N, H, n_cells)."""
    flat = data.pickups.reshape(len(data.pickups), -1).astype(np.float32)
    steps = origins[:, None] + np.arange(1, horizon + 1)[None, :]
    return flat[steps][:, :, cells]


@dataclass
class Forecast:
    name: str
    split: str
    origins: np.ndarray            # (N,)
    y_pred: np.ndarray             # (N, H, C) real trip counts
    cells: np.ndarray              # (C,) flat cell ids
    lower: np.ndarray | None = None  # optional prediction interval
    upper: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}_{self.split}.npz"
        arrays = {"origins": self.origins, "y_pred": self.y_pred.astype(np.float32), "cells": self.cells}
        if self.lower is not None:
            arrays["lower"], arrays["upper"] = self.lower.astype(np.float32), self.upper.astype(np.float32)
        np.savez_compressed(path, meta=json.dumps(self.meta), **arrays)
        return path

    @classmethod
    def load(cls, path: Path) -> "Forecast":
        z = np.load(path, allow_pickle=False)
        name, split = path.stem.rsplit("_", 1)
        return cls(name=name, split=split, origins=z["origins"], y_pred=z["y_pred"], cells=z["cells"],
                   lower=z["lower"] if "lower" in z else None, upper=z["upper"] if "upper" in z else None,
                   meta=json.loads(str(z["meta"])))


def grid_to_cells(pred_grid: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """(N, H, rows, cols) -> (N, H, C) for the given flat cell ids."""
    n, h = pred_grid.shape[:2]
    return pred_grid.reshape(n, h, -1)[:, :, cells]
