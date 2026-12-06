"""Compare every saved test forecast; write tables to artifacts/metrics and figures to artifacts/figures/results.

Usage:  python scripts/evaluate.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from taxi_demand.config import load_config
from taxi_demand.data.processed import load_processed
from taxi_demand.evaluation import plots
from taxi_demand.evaluation.evaluate import compare, load_forecasts, _align, _common
from taxi_demand.evaluation.protocol import targets


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    H, slot = int(cfg["forecast"]["horizon"]), int(cfg["time"]["slot_minutes"])
    fcs = load_forecasts(cfg.artifacts_dir / "predictions", "test")
    if not fcs:
        raise SystemExit("no forecasts found - run scripts/train.py first")

    res = compare(data, fcs, H, slot, float(cfg["evaluation"]["mape_min_actual"]))
    mdir = cfg.artifacts_dir / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    for k, df in res.items():
        df.to_csv(mdir / f"comparison_{k}.csv", index=False)
    floor = res["overall"].attrs["noise_floor_mae"]

    fdir = cfg.artifacts_dir / "figures" / "results"
    ov = res["overall"]
    plots.plot_overall(ov, "MAE", floor, fdir / "overall_mae.png")
    plots.plot_overall(ov, "RMSE", None, fdir / "overall_rmse.png")
    main_models = [m for m in ("hist_avg", "xgboost", "lstm", "cnn_lstm", "hybrid_ensemble", "hybrid_residual") if m in fcs]
    plots.plot_by(res["by_horizon"], "minutes", "MAE", main_models, fdir / "mae_by_horizon.png",
                  "MAE by forecast horizon", "minutes ahead")
    plots.plot_by(res["by_hour"], "hour", "MAE", main_models, fdir / "mae_by_hour.png", "MAE by hour of day", "hour")
    best = ov.sort_values("MAE").iloc[0]["model"]
    plots.plot_cell_error_map(res["by_cell"], best, data.grid, "WAPE", fdir / f"cell_wape_{best}.png")

    # one test week for the busiest cell
    origins = _common(fcs)
    cells = next(iter(fcs.values())).cells
    y = targets(data, origins, H, cells)
    j = int(np.argmax(y.mean(axis=(0, 1))))
    week = slice(0, 7 * cfg.slots_per_day)
    ts = data.timestamps[origins + 1][week]
    preds = {m: _align(fcs[m], origins)[week, 0, j] for m in main_models}
    plots.plot_series(ts, y[week, 0, j], preds, f"Cell {int(cells[j])} (busiest) — 30-min-ahead forecasts, first test week",
                      fdir / "series_busiest_cell.png")

    imp_path = mdir / "xgb_feature_importance.csv"
    if imp_path.exists():
        plots.plot_feature_importance(pd.read_csv(imp_path), path=fdir / "xgb_feature_importance.png")
    for m in ("cnn_lstm", "lstm"):
        hp = mdir / f"{m}_history.json"
        if hp.exists():
            plots.plot_learning_curves(json.loads(hp.read_text()), f"{m} learning curve", fdir / f"{m}_learning_curve.png")

    cols = ["label", "MAE", "RMSE", "WAPE", "MAPE", "R2", "train_seconds"]
    print(ov[cols].round(3).to_string(index=False))
    print(f"\nPoisson noise floor (MAE of a perfect rate model): {floor:.3f}")
    print(res["by_horizon"].pivot(index="label", columns="minutes", values="MAE").round(3).to_string())


if __name__ == "__main__":
    main()
