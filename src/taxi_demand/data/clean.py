"""Trip cleaning (port of the old ``clean_data_haversine``) with a per-rule report."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def clean_trips(df: pd.DataFrame, rules: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the cleaning rules in order and record how many rows each rule removes."""
    df = df.copy()
    steps: list[dict[str, Any]] = []
    q = float(rules["upper_quantile"])

    def apply(name: str, mask: pd.Series) -> None:
        nonlocal df
        before = len(df)
        df = df[mask.values]
        steps.append({"rule": name, "removed": before - len(df), "remaining": len(df)})

    n_raw = len(df)
    coords = ["pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude"]
    apply("zero_gps", (df[coords] != 0).all(axis=1))

    b = rules["nyc_bbox"]
    apply(
        "nyc_bbox",
        df.pickup_latitude.between(b["lat_min"], b["lat_max"])
        & df.pickup_longitude.between(b["lon_min"], b["lon_max"])
        & df.dropoff_latitude.between(b["lat_min"], b["lat_max"])
        & df.dropoff_longitude.between(b["lon_min"], b["lon_max"]),
    )

    d = rules["duration_s"]
    apply("duration_range", (df.trip_duration > d["min"]) & (df.trip_duration < d["max"]))
    apply("duration_quantile", df.trip_duration <= df.trip_duration.quantile(q))

    df["distance_m"] = haversine_m(
        df.pickup_latitude.values, df.pickup_longitude.values,
        df.dropoff_latitude.values, df.dropoff_longitude.values,
    )
    apply("distance_min", df.distance_m > rules["distance_m_min"])
    apply("distance_quantile", df.distance_m <= df.distance_m.quantile(q))

    p = rules["passenger_count"]
    apply("passenger_count", df.passenger_count.between(p["min"], p["max"]))

    df["speed_kmh"] = df.distance_m / df.trip_duration * 3.6
    s = rules["speed_kmh"]
    apply("speed_range", (df.speed_kmh > s["min"]) & (df.speed_kmh < s["max"]))
    apply("speed_quantile", df.speed_kmh <= df.speed_kmh.quantile(q))

    report = {
        "raw_rows": n_raw,
        "clean_rows": len(df),
        "removed_total": n_raw - len(df),
        "removed_pct": round(100 * (n_raw - len(df)) / n_raw, 3),
        "steps": steps,
        "avg_speed_kmh": round(float(df.speed_kmh.mean()), 3),
        "median_duration_s": float(df.trip_duration.median()),
        "median_distance_m": round(float(df.distance_m.median()), 1),
    }
    return df.reset_index(drop=True), report
