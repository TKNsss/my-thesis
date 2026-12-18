"""Everything a simulation run reads but never changes: roads, customers, congestion, forecasts."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..data.grid import Grid
from .roads import RoadNetwork

ORACLE = "oracle"           # pseudo-model: the real future demand (upper bound, experiments only)


@dataclass
class World:
    grid: Grid
    roads: RoadNetwork
    trips: pd.DataFrame                  # sorted by pickup_datetime
    congestion: dict[str, list[float]]   # "weekday" / "weekend" -> 24 travel-time factors
    cells: np.ndarray                    # (C,) active cells
    staging: np.ndarray                  # (C, K) road nodes where repositioned taxis wait
    origin_ts: pd.DatetimeIndex          # forecast origins (last observed slot)
    preds: dict[str, np.ndarray]         # model -> (N, H, C)
    slot: pd.Timedelta
    _staging_tree: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict, repr=False)

    @staticmethod
    def available(cfg: Config) -> bool:
        d = cfg.artifacts_dir / "app"
        return all((d / f).exists() for f in ("predictions_test.npz", "simulation/staging.npz", "simulation/trips.parquet",
                                              "simulation/congestion.json", "simulation/roads.npz"))

    @classmethod
    def load(cls, cfg: Config) -> "World":
        d: Path = cfg.artifacts_dir / "app" / "simulation"
        z = np.load(cfg.artifacts_dir / "app" / "predictions_test.npz")
        s = np.load(d / "staging.npz")
        if not np.array_equal(s["cells"], z["cells"]):
            raise RuntimeError("active cells changed - run scripts/build_simulation.py again")
        preds = {k[5:]: z[k].astype(np.float32) for k in z.files if k.startswith("pred_")}
        preds[ORACLE] = z["y_true"].astype(np.float32)
        return cls(grid=Grid.from_config(cfg["grid"]), roads=RoadNetwork.load(d / "roads.npz"),
                   trips=pd.read_parquet(d / "trips.parquet"),
                   congestion=json.loads((d / "congestion.json").read_text()),
                   cells=z["cells"].astype(int), staging=s["nodes"],
                   origin_ts=pd.DatetimeIndex(z["origin_ts"].view("datetime64[ns]")), preds=preds,
                   slot=pd.Timedelta(minutes=int(cfg["time"]["slot_minutes"])))

    @property
    def first_start(self) -> pd.Timestamp:
        return self.origin_ts[0] + self.slot

    @property
    def end(self) -> pd.Timestamp:
        return self.origin_ts[-1] + 2 * self.slot

    def travel_factor(self, ts: pd.Timestamp) -> float:
        """Real travel time / free-flow travel time, interpolated between hours."""
        f = self.congestion["weekend" if ts.day_of_week >= 5 else "weekday"]
        x = ts.hour + ts.minute / 60 - 0.5          # factor of hour h applies at h:30
        h = int(np.floor(x))
        return f[h % 24] * (1 - (x - h)) + f[(h + 1) % 24] * (x - h)

    def to_staging(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        """Routing tree towards a staging node (cached: there are only a few hundred of them)."""
        if node not in self._staging_tree:
            self._staging_tree[node] = self.roads.times_to(node)
        return self._staging_tree[node]

    def expected_demand(self, ts: pd.Timestamp, model: str) -> np.ndarray:
        """Forecast pickups per active cell for the 30 minutes after ``ts``.

        Uses the forecast issued when the last *complete* slot ended, so nothing after ``ts`` is seen.
        The 30-minute window covers the rest of the current slot (h=1) and the start of the next (h=2).
        """
        now = ts.floor(self.slot)
        i = int(self.origin_ts.get_indexer([now - self.slot])[0])
        if i < 0:
            raise ValueError(f"no forecast available at {ts}")
        f = (ts - now) / self.slot
        p = self.preds[model][i]
        return np.clip((1 - f) * p[0] + f * p[1], 0, None)
