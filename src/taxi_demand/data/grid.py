"""Regular geographic grid: lat/lon -> (row, col) cell.

Row 0 is the southern edge, col 0 the western edge. Neighbouring cells are
neighbouring areas on the map, which is what makes the CNN meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Grid:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    rows: int
    cols: int

    @classmethod
    def from_config(cls, g: dict[str, Any]) -> "Grid":
        return cls(g["lat_min"], g["lat_max"], g["lon_min"], g["lon_max"], int(g["rows"]), int(g["cols"]))

    @property
    def n_cells(self) -> int:
        return self.rows * self.cols

    @property
    def dlat(self) -> float:
        return (self.lat_max - self.lat_min) / self.rows

    @property
    def dlon(self) -> float:
        return (self.lon_max - self.lon_min) / self.cols

    def assign(self, lat, lon) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (row, col, cell_id); points outside the grid get -1 everywhere."""
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        inside = (lat >= self.lat_min) & (lat < self.lat_max) & (lon >= self.lon_min) & (lon < self.lon_max)
        row = np.floor((lat - self.lat_min) / self.dlat).astype(int)
        col = np.floor((lon - self.lon_min) / self.dlon).astype(int)
        row = np.where(inside, np.clip(row, 0, self.rows - 1), -1)
        col = np.where(inside, np.clip(col, 0, self.cols - 1), -1)
        cell = np.where(inside, row * self.cols + col, -1)
        return row, col, cell

    def cell_id(self, row: int, col: int) -> int:
        return row * self.cols + col

    def cells(self) -> list[dict[str, Any]]:
        out = []
        for r in range(self.rows):
            for c in range(self.cols):
                s, w = self.lat_min + r * self.dlat, self.lon_min + c * self.dlon
                out.append({
                    "cell": self.cell_id(r, c), "row": r, "col": c,
                    "lat_min": s, "lat_max": s + self.dlat, "lon_min": w, "lon_max": w + self.dlon,
                    "lat": s + self.dlat / 2, "lon": w + self.dlon / 2,
                })
        return out

    def geojson(self, properties: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
        feats = []
        for c in self.cells():
            ring = [[c["lon_min"], c["lat_min"]], [c["lon_max"], c["lat_min"]], [c["lon_max"], c["lat_max"]],
                    [c["lon_min"], c["lat_max"]], [c["lon_min"], c["lat_min"]]]
            props = {"cell": c["cell"], "row": c["row"], "col": c["col"], "lat": c["lat"], "lon": c["lon"]}
            if properties and c["cell"] in properties:
                props.update(properties[c["cell"]])
            feats.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [ring]}})
        return {"type": "FeatureCollection", "features": feats}
