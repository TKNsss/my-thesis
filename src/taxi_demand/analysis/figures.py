"""Matplotlib figures for the data-analysis chapter (used by scripts and notebooks)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:   # keep the inline backend inside notebooks
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path: Path | None):
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    return fig


def plot_daily_series(daily: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(daily.date, daily.trips, lw=1, color="#4C72B0", label="trips/day")
    ax.plot(daily.date, daily.rolling_7d, lw=2, color="#DD8452", label="7-day mean")
    h, s = daily[daily.is_holiday], daily[daily.is_special]
    ax.scatter(h.date, h.trips, color="green", zorder=3, label="US holiday")
    ax.scatter(s.date, s.trips, color="red", zorder=3, label="blizzard (Jan 23–25)")
    ax.set_ylabel("trips per day"); ax.set_title("Daily taxi pickups, Jan–Jun 2016"); ax.legend(loc="lower right")
    return _save(fig, path)


def plot_hourly_profile(hourly: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hourly.hour, hourly.weekday, marker="o", label="weekday")
    ax.plot(hourly.hour, hourly.weekend, marker="s", label="weekend")
    ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("hour of day"); ax.set_ylabel("mean trips per hour")
    ax.set_title("Hourly demand profile"); ax.legend()
    return _save(fig, path)


def plot_heatmap(table: pd.DataFrame, path=None, title="Mean trips by weekday × hour"):
    fig, ax = plt.subplots(figsize=(12, 3.8))
    im = ax.imshow(table.values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(table.index)), table.index); ax.set_xticks(range(24)); ax.set_xlabel("hour")
    ax.grid(False); ax.set_title(title); fig.colorbar(im, ax=ax, label="trips/hour")
    return _save(fig, path)


def plot_weekday(weekday: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(weekday.day, weekday.mean_trips_per_day, color="#4C72B0")
    ax.set_ylabel("mean trips per day"); ax.set_title("Demand by day of week")
    return _save(fig, path)


def plot_distributions(trips: pd.DataFrame, raw: pd.DataFrame | None = None, path=None):
    specs = [("trip_duration", 1 / 60, "duration (min)"), ("distance_m", 1 / 1000, "distance (km)"),
             ("speed_kmh", 1, "speed (km/h)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (col, k, label) in zip(axes, specs):
        clean = trips[col] * k
        hi = float(clean.quantile(0.995))
        if raw is not None and col in raw:
            ax.hist((raw[col] * k).clip(upper=hi), bins=80, range=(0, hi), alpha=0.45, color="grey", label="raw")
        ax.hist(clean, bins=80, range=(0, hi), alpha=0.75, color="#4C72B0", label="cleaned")
        ax.set_xlabel(label); ax.set_yscale("log"); ax.legend()
    axes[0].set_ylabel("trips (log)")
    fig.suptitle("Trip distributions before / after cleaning")
    return _save(fig, path)


def _draw_grid(ax, grid, active=None):
    for c in grid.cells():
        is_active = active is not None and active[c["row"], c["col"]]
        ax.add_patch(Rectangle((c["lon_min"], c["lat_min"]), grid.dlon, grid.dlat, fill=False,
                               lw=1.4 if is_active else 0.4, ec="black" if is_active else "grey"))


def plot_pickup_density(trips: pd.DataFrame, grid, active=None, path=None, sample=300_000, seed=42):
    s = trips.sample(min(sample, len(trips)), random_state=seed)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.hexbin(s.pickup_longitude, s.pickup_latitude, gridsize=220, bins="log", cmap="inferno",
              extent=(-74.05, -73.75, 40.60, 40.90))
    _draw_grid(ax, grid, active)
    ax.set_xlim(-74.05, -73.75); ax.set_ylim(40.60, 40.90); ax.set_aspect(1 / np.cos(np.radians(40.75)))
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.grid(False)
    ax.set_title("Pickup density with the 10×10 forecasting grid (bold = active cells)")
    return _save(fig, path)


def plot_grid_mean(mean_hw: np.ndarray, active: np.ndarray, path=None, title="Mean pickups per 30-min slot (train)"):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    im = ax.imshow(mean_hw, origin="lower", cmap="YlOrRd")
    for r in range(mean_hw.shape[0]):
        for c in range(mean_hw.shape[1]):
            ax.text(c, r, f"{mean_hw[r, c]:.1f}", ha="center", va="center", fontsize=7,
                    color="black", fontweight="bold" if active[r, c] else "normal")
    ax.set_xlabel("col (west → east)"); ax.set_ylabel("row (south → north)"); ax.grid(False)
    ax.set_title(title); fig.colorbar(im, ax=ax)
    return _save(fig, path)


def plot_kmeans_selection(summary: pd.DataFrame, best_k: int, path=None):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(summary.k, summary.silhouette, marker="o", label="silhouette (↑)")
    ax2 = ax.twinx()
    ax2.plot(summary.k, summary.davies_bouldin, marker="s", color="#DD8452", label="Davies–Bouldin (↓)")
    ax.axvline(best_k, color="green", ls="--", label=f"chosen K={best_k}")
    ax.set_xlabel("K"); ax.set_ylabel("silhouette"); ax2.set_ylabel("Davies–Bouldin"); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best"); ax.set_title("Choosing the number of hotspot clusters")
    return _save(fig, path)


def plot_hotspots(trips: pd.DataFrame, labels: np.ndarray, centers: pd.DataFrame, grid=None, path=None):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(trips.pickup_longitude, trips.pickup_latitude, c=labels, s=0.3, cmap="tab20", alpha=0.5)
    ax.scatter(centers.lon, centers.lat, marker="X", s=120, c="black")
    for _, r in centers.iterrows():
        ax.annotate(f"{int(r.cluster)}", (r.lon, r.lat), xytext=(4, 4), textcoords="offset points", fontsize=8)
    if grid is not None:
        _draw_grid(ax, grid)
    ax.set_xlim(-74.05, -73.75); ax.set_ylim(40.60, 40.90); ax.set_aspect(1 / np.cos(np.radians(40.75)))
    ax.set_title(f"KMeans pickup hotspots (K={len(centers)})"); ax.grid(False)
    return _save(fig, path)
