"""Exploratory analysis of NYC taxi traffic data.

Every function returns plain DataFrames/dicts so the same numbers feed the
notebooks, the thesis figures and the web app.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..features.calendar import us_holidays

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Approximate airport boxes (lat_min, lat_max, lon_min, lon_max)
AIRPORTS = {
    "JFK": (40.62, 40.67, -73.83, -73.75),
    "LaGuardia": (40.76, 40.79, -73.89, -73.85),
}


def summary(trips: pd.DataFrame) -> dict[str, Any]:
    days = trips.pickup_datetime.dt.normalize().nunique()
    return {
        "trips": int(len(trips)),
        "start": str(trips.pickup_datetime.min()),
        "end": str(trips.pickup_datetime.max()),
        "days": int(days),
        "trips_per_day": round(len(trips) / days, 1),
        "median_duration_min": round(float(trips.trip_duration.median()) / 60, 2),
        "median_distance_km": round(float(trips.distance_m.median()) / 1000, 3),
        "mean_speed_kmh": round(float(trips.speed_kmh.mean()), 2),
        "mean_passengers": round(float(trips.passenger_count.mean()), 3),
    }


def hourly_profile(trips: pd.DataFrame) -> pd.DataFrame:
    """Mean trips per hour of day, split weekday vs weekend."""
    t = trips.pickup_datetime
    df = pd.DataFrame({"hour": t.dt.hour, "weekend": t.dt.dayofweek >= 5, "day": t.dt.normalize()})
    counts = df.groupby(["weekend", "day", "hour"]).size().groupby(["weekend", "hour"]).mean().unstack(0)
    counts.columns = ["weekday" if not c else "weekend" for c in counts.columns]
    return counts.reset_index()


def weekday_profile(trips: pd.DataFrame) -> pd.DataFrame:
    t = trips.pickup_datetime
    per_day = t.dt.normalize().value_counts().sort_index()
    out = per_day.groupby(per_day.index.dayofweek).mean().rename("mean_trips_per_day").rename_axis("dow").reset_index()
    out["day"] = [DOW_NAMES[d] for d in out.dow]
    return out


def hour_weekday_heatmap(trips: pd.DataFrame) -> pd.DataFrame:
    """Mean trips for each (weekday, hour) — rows Mon..Sun, cols 0..23."""
    t = trips.pickup_datetime
    df = pd.DataFrame({"dow": t.dt.dayofweek, "hour": t.dt.hour, "day": t.dt.normalize()})
    n_days = df.groupby("dow").day.nunique()
    table = df.groupby(["dow", "hour"]).size().unstack(fill_value=0).div(n_days, axis=0)
    table.index = [DOW_NAMES[d] for d in table.index]
    return table


def daily_series(trips: pd.DataFrame, special_days=()) -> pd.DataFrame:
    per_day = trips.pickup_datetime.dt.normalize().value_counts().sort_index()
    hol = us_holidays(sorted(set(per_day.index.year)))
    df = per_day.rename("trips").rename_axis("date").reset_index()
    df["dow"] = df.date.dt.dayofweek
    df["is_holiday"] = df.date.isin(list(hol))
    df["is_special"] = df.date.isin([pd.Timestamp(d) for d in special_days])
    df["rolling_7d"] = df.trips.rolling(7, center=True, min_periods=1).mean()
    return df


def monthly_counts(trips: pd.DataFrame) -> pd.DataFrame:
    return trips.pickup_datetime.dt.to_period("M").astype(str).value_counts().sort_index() \
        .rename("trips").rename_axis("month").reset_index()


def distribution(values: pd.Series, bins: int = 60, upper_q: float = 0.99) -> pd.DataFrame:
    v = values.dropna()
    hi = float(v.quantile(upper_q))
    counts, edges = np.histogram(v.clip(upper=hi), bins=bins, range=(float(v.min()), hi))
    return pd.DataFrame({"left": edges[:-1], "right": edges[1:], "count": counts})


def airport_share(trips: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (la0, la1, lo0, lo1) in AIRPORTS.items():
        pu = trips.pickup_latitude.between(la0, la1) & trips.pickup_longitude.between(lo0, lo1)
        do = trips.dropoff_latitude.between(la0, la1) & trips.dropoff_longitude.between(lo0, lo1)
        rows.append({"airport": name, "pickups": int(pu.sum()), "dropoffs": int(do.sum()),
                     "pickup_share_pct": round(100 * pu.mean(), 2), "dropoff_share_pct": round(100 * do.mean(), 2)})
    return pd.DataFrame(rows)


def cell_demand_table(tensor: np.ndarray, idx: np.ndarray, grid, active: np.ndarray) -> pd.DataFrame:
    """Per-cell mean/std/max of pickups per slot over the given slot indices."""
    p = tensor[idx, 0].astype(float)
    rows = []
    for c in grid.cells():
        r, k = c["row"], c["col"]
        s = p[:, r, k]
        rows.append({**{x: c[x] for x in ("cell", "row", "col", "lat", "lon")},
                     "active": bool(active[r, k]), "mean": s.mean(), "std": s.std(), "max": s.max(),
                     "zero_share": float((s == 0).mean())})
    return pd.DataFrame(rows)
