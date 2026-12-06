"""The ONE definition of calendar features, shared by EDA, XGBoost and the deep models.

(The old notebook had three different definitions of rush/business/night hours
and an empty holiday set for XGBoost.)
"""
from __future__ import annotations

from collections.abc import Iterable

import holidays
import numpy as np
import pandas as pd

CALENDAR_COLS = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "slot_sin", "slot_cos",
    "is_weekend", "is_holiday", "is_special", "is_morning_rush", "is_evening_rush", "is_night",
]


def us_holidays(years: Iterable[int]) -> set[pd.Timestamp]:
    cal = holidays.country_holidays("US", subdiv="NY", years=list(years))
    return {pd.Timestamp(d) for d in cal}


def calendar_features(timestamps, special_days: Iterable[str] = (), slots_per_day: int = 48) -> pd.DataFrame:
    ts = pd.DatetimeIndex(timestamps)
    days = ts.normalize()
    hol = us_holidays(sorted(set(ts.year)))
    special = {pd.Timestamp(d) for d in special_days}
    hour = ts.hour.to_numpy()
    dow = ts.dayofweek.to_numpy()
    slot = (ts.hour * 60 + ts.minute).to_numpy() * slots_per_day // (24 * 60)

    df = pd.DataFrame(index=ts)
    df["hour"] = hour
    df["dow"] = dow
    df["slot_of_day"] = slot
    df["month"] = ts.month.to_numpy()
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    df["slot_sin"] = np.sin(2 * np.pi * slot / slots_per_day)
    df["slot_cos"] = np.cos(2 * np.pi * slot / slots_per_day)
    df["is_weekend"] = (dow >= 5).astype(np.int8)
    df["is_holiday"] = days.isin(list(hol)).astype(np.int8)
    df["is_special"] = days.isin(list(special)).astype(np.int8)
    df["is_morning_rush"] = ((hour >= 7) & (hour < 10) & (dow < 5)).astype(np.int8)
    df["is_evening_rush"] = ((hour >= 16) & (hour < 20) & (dow < 5)).astype(np.int8)
    df["is_night"] = ((hour >= 0) & (hour < 6)).astype(np.int8)
    return df
