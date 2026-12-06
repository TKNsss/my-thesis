"""Precompute everything the web app shows (EDA, metrics, test predictions) into artifacts/app/.

Usage:  python scripts/export_for_app.py      (after prepare_data, run_analysis, train, evaluate)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from taxi_demand.config import load_config
from taxi_demand.data.processed import load_processed
from taxi_demand.evaluation.evaluate import DISPLAY_NAMES, _align, _common, load_forecasts
from taxi_demand.evaluation.protocol import targets


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    H, slot = int(cfg["forecast"]["horizon"]), int(cfg["time"]["slot_minutes"])
    A, M = cfg.artifacts_dir / "analysis", cfg.artifacts_dir / "metrics"
    out = cfg.artifacts_dir / "app"
    out.mkdir(parents=True, exist_ok=True)

    # ---- meta --------------------------------------------------------------
    grid_meta = json.loads((cfg.processed_dir / "grid.json").read_text())
    clusters = json.loads((A / "cell_clusters.json").read_text())["cell_to_cluster"]
    for f in grid_meta["geojson"]["features"]:
        f["properties"]["cluster"] = clusters.get(str(f["properties"]["cell"]))
    fcs = load_forecasts(cfg.artifacts_dir / "predictions", "test")
    models = [{"id": m, "label": DISPLAY_NAMES.get(m, m)} for m in fcs]
    meta = {
        "summary": json.loads((A / "summary.json").read_text()),
        "cleaning": json.loads((cfg.processed_dir / "cleaning_report.json").read_text()),
        "grid": grid_meta["grid"], "geojson": grid_meta["geojson"], "splits": grid_meta["splits"],
        "n_active": grid_meta["n_active"], "active_share_of_pickups": grid_meta["active_share_of_pickups"],
        "slot_minutes": slot, "horizon": H, "models": models,
        "test_range": [str(data.timestamps[data.splits["test"][0]]), str(data.timestamps[data.splits["test"][-1]])],
    }
    (out / "meta.json").write_text(json.dumps(meta))

    # ---- EDA ---------------------------------------------------------------
    heat = pd.read_csv(A / "hour_weekday_heatmap.csv", index_col=0)
    eda = {
        "hourly": records(pd.read_csv(A / "hourly_profile.csv")),
        "weekday": records(pd.read_csv(A / "weekday_profile.csv")),
        "heatmap": {"rows": heat.index.tolist(), "cols": [int(c) for c in heat.columns], "values": heat.round(2).values.tolist()},
        "daily": records(pd.read_csv(A / "daily_series.csv")[["date", "trips", "rolling_7d", "is_holiday", "is_special"]]),
        "monthly": records(pd.read_csv(A / "monthly_counts.csv")),
        "distributions": {c: records(pd.read_csv(A / f"dist_{c}.csv")) for c in ("trip_duration", "distance_m", "speed_kmh")},
        "airports": records(pd.read_csv(A / "airport_share.csv")),
        "kmeans_selection": records(pd.read_csv(A / "kmeans_selection.csv")),
        "kmeans_centers": records(pd.read_csv(A / "kmeans_centers.csv")),
        "cells": records(pd.read_csv(A / "cell_demand_train.csv")),
    }
    (out / "eda.json").write_text(json.dumps(eda))

    # ---- metrics -------------------------------------------------------------
    metrics = {k: records(pd.read_csv(M / f"comparison_{k}.csv"))
               for k in ("overall", "by_horizon", "by_hour", "by_cell", "by_daytype", "noise_floor", "dm_test")
               if (M / f"comparison_{k}.csv").exists()}
    if (M / "xgb_feature_importance.csv").exists():
        metrics["feature_importance"] = records(pd.read_csv(M / "xgb_feature_importance.csv").head(20))
    metrics["learning_curves"] = {m: json.loads((M / f"{m}_history.json").read_text())
                                  for m in ("cnn_lstm", "lstm") if (M / f"{m}_history.json").exists()}
    opt = M / "optimizer_comparison.csv"
    if opt.exists():
        metrics["optimizer_comparison"] = records(pd.read_csv(opt))
    (out / "metrics.json").write_text(json.dumps(metrics))

    # ---- test predictions + 80% intervals from validation residuals ------------
    origins = _common(fcs)
    cells = next(iter(fcs.values())).cells
    arrays = {"origins": origins, "cells": cells,
              "origin_ts": np.asarray(data.timestamps[origins], dtype="datetime64[ns]").view("int64"),
              "y_true": targets(data, origins, H, cells).astype(np.int16)}
    val = load_forecasts(cfg.artifacts_dir / "predictions", "val")
    intervals = {}
    for m, fc in fcs.items():
        arrays[f"pred_{m}"] = _align(fc, origins).astype(np.float16)
        if m in val:
            yv = targets(data, val[m].origins, H, cells)
            resid = yv - val[m].y_pred
            intervals[m] = {"q10": np.quantile(resid, 0.1, axis=(0, 2)).round(3).tolist(),
                            "q90": np.quantile(resid, 0.9, axis=(0, 2)).round(3).tolist()}
    np.savez_compressed(out / "predictions_test.npz", **arrays)
    (out / "intervals.json").write_text(json.dumps(intervals))
    print(f"exported to {out}: models={list(fcs)}, origins={len(origins)}, cells={len(cells)}")


if __name__ == "__main__":
    main()
