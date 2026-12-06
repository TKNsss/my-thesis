"""Save / load the processed demand dataset shared by every model."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from .grid import Grid


@dataclass
class DemandData:
    tensor: np.ndarray              # (T, 2, H, W) int32: pickups, dropoffs
    timestamps: pd.DatetimeIndex    # (T,) slot start times (naive NYC local time)
    splits: dict[str, np.ndarray]   # slot indices per split
    active: np.ndarray              # (H, W) bool: cells evaluated / used for training
    grid: Grid

    @property
    def pickups(self) -> np.ndarray:
        return self.tensor[:, 0]

    @property
    def active_cells(self) -> np.ndarray:
        """Flat cell ids of active cells (row * cols + col)."""
        return np.flatnonzero(self.active.ravel())


def save_processed(path_dir: Path, data: DemandData, grid_meta: dict) -> None:
    path_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path_dir / "demand.npz",
        tensor=data.tensor,
        timestamps=np.asarray(data.timestamps, dtype="datetime64[ns]").view("int64"),  # unit-safe (pandas 3 uses us)
        train=data.splits["train"], val=data.splits["val"], test=data.splits["test"],
        active=data.active,
    )
    with open(path_dir / "grid.json", "w", encoding="utf-8") as f:
        json.dump(grid_meta, f, indent=2)


def load_processed(cfg: Config) -> DemandData:
    z = np.load(cfg.processed_dir / "demand.npz")
    return DemandData(
        tensor=z["tensor"],
        timestamps=pd.DatetimeIndex(z["timestamps"].view("datetime64[ns]")),
        splits={k: z[k] for k in ("train", "val", "test")},
        active=z["active"].astype(bool),
        grid=Grid.from_config(cfg["grid"]),
    )
