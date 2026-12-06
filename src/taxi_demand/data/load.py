"""Read the raw Kaggle NYC taxi CSV.

IMPORTANT: pickup/dropoff timestamps in this dataset are already New York local
time (the hourly profile has its minimum at 04-05h and its peak at 18-19h).
They are parsed as *naive* local timestamps and are never timezone-converted
(the old notebook converted UTC -> America/New_York and shifted everything by
4-5 hours).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_DTYPES = {
    "id": "string",
    "vendor_id": "int8",
    "passenger_count": "int8",
    "pickup_longitude": "float64",
    "pickup_latitude": "float64",
    "dropoff_longitude": "float64",
    "dropoff_latitude": "float64",
    "store_and_fwd_flag": "category",
    "trip_duration": "int32",
}


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=RAW_DTYPES)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], format="%Y-%m-%d %H:%M:%S")
    df["dropoff_datetime"] = pd.to_datetime(df["dropoff_datetime"], format="%Y-%m-%d %H:%M:%S")
    return df
