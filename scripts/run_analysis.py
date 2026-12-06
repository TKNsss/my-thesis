"""Phase 2: data analysis (EDA + KMeans hotspots).

Writes tables to artifacts/analysis/ and figures to artifacts/figures/eda/.
KMeans is fit on the TRAIN period only, because the cluster id of each cell is
later used as an XGBoost feature.

Usage:  python scripts/run_analysis.py
"""
from __future__ import annotations

import json

import pandas as pd

from taxi_demand.analysis import eda, figures
from taxi_demand.analysis.clustering import (assign_cells_to_clusters, choose_k, cluster_centers,
                                             kmeans_grid_search, _to_km)
from taxi_demand.config import load_config
from taxi_demand.data.load import load_raw
from taxi_demand.data.processed import load_processed


def main() -> None:
    cfg = load_config()
    out = cfg.artifacts_dir / "analysis"
    fig_dir = cfg.artifacts_dir / "figures" / "eda"
    out.mkdir(parents=True, exist_ok=True)

    trips = pd.read_parquet(cfg.interim_dir / "trips_clean.parquet")
    data = load_processed(cfg)
    special = cfg["special_days"]

    print("EDA tables ...")
    summ = eda.summary(trips)
    hourly, weekday = eda.hourly_profile(trips), eda.weekday_profile(trips)
    heat, daily = eda.hour_weekday_heatmap(trips), eda.daily_series(trips, special)
    monthly, airports = eda.monthly_counts(trips), eda.airport_share(trips)
    cells = eda.cell_demand_table(data.tensor, data.splits["train"], data.grid, data.active)

    hourly.to_csv(out / "hourly_profile.csv", index=False)
    weekday.to_csv(out / "weekday_profile.csv", index=False)
    heat.to_csv(out / "hour_weekday_heatmap.csv")
    daily.to_csv(out / "daily_series.csv", index=False)
    monthly.to_csv(out / "monthly_counts.csv", index=False)
    airports.to_csv(out / "airport_share.csv", index=False)
    cells.to_csv(out / "cell_demand_train.csv", index=False)
    for col in ("trip_duration", "distance_m", "speed_kmh"):
        eda.distribution(trips[col]).to_csv(out / f"dist_{col}.csv", index=False)

    print("EDA figures ...")
    raw = load_raw(cfg.raw_csv)
    from taxi_demand.data.clean import haversine_m
    raw["distance_m"] = haversine_m(raw.pickup_latitude, raw.pickup_longitude, raw.dropoff_latitude, raw.dropoff_longitude)
    raw["speed_kmh"] = raw.distance_m / raw.trip_duration.clip(lower=1) * 3.6
    figures.plot_daily_series(daily, fig_dir / "daily_series.png")
    figures.plot_hourly_profile(hourly, fig_dir / "hourly_profile.png")
    figures.plot_heatmap(heat, fig_dir / "hour_weekday_heatmap.png")
    figures.plot_weekday(weekday, fig_dir / "weekday_profile.png")
    figures.plot_distributions(trips, raw, fig_dir / "distributions_raw_vs_clean.png")
    figures.plot_pickup_density(trips, data.grid, data.active, fig_dir / "pickup_density_grid.png")
    figures.plot_grid_mean(data.pickups[data.splits["train"]].mean(0), data.active, fig_dir / "grid_mean_demand.png")

    print("KMeans hotspots (train period) ...")
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    tr = trips[trips.pickup_datetime < train_end]
    summary_k, models = kmeans_grid_search(tr.pickup_latitude, tr.pickup_longitude, seed=cfg.seed)
    best_k = choose_k(summary_k)
    km = models[best_k]
    centers = cluster_centers(km, tr.pickup_latitude, tr.pickup_longitude)
    cell_clusters = assign_cells_to_clusters(km, data.grid.cells())
    summary_k.to_csv(out / "kmeans_selection.csv", index=False)
    centers.to_csv(out / "kmeans_centers.csv", index=False)
    with open(out / "cell_clusters.json", "w") as f:
        json.dump({"k": best_k, "cell_to_cluster": cell_clusters}, f, indent=2)
    figures.plot_kmeans_selection(summary_k, best_k, fig_dir / "kmeans_selection.png")
    sample = tr.sample(150_000, random_state=cfg.seed)
    figures.plot_hotspots(sample, km.predict(_to_km(sample.pickup_latitude, sample.pickup_longitude)),
                          centers, data.grid, fig_dir / "kmeans_hotspots.png")

    summ["kmeans_k"] = best_k
    summ["airports"] = airports.to_dict("records")
    with open(out / "summary.json", "w") as f:
        json.dump(summ, f, indent=2)

    print(json.dumps(summ, indent=2))
    print(summary_k.round(3).to_string(index=False))
    print(f"chosen K = {best_k}; top hotspots:\n{centers.head(5).round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
