"""Comparison tables for all saved forecasts (real trip counts, same origins/cells)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson, t as student_t

from ..data.processed import DemandData
from .metrics import compute_metrics
from .protocol import Forecast, targets

DISPLAY_NAMES = {
    "naive": "Naive (last value)",
    "seasonal_day": "Seasonal naive (1 day)",
    "seasonal_week": "Seasonal naive (1 week)",
    "hist_avg": "Historical average",
    "xgboost": "XGBoost",
    "lstm": "LSTM (no CNN, ablation)",
    "cnn_lstm": "CNN-LSTM",
    "hybrid_ensemble": "Hybrid H1: weighted ensemble",
    "hybrid_residual": "Hybrid H2: CNN-LSTM + XGBoost residual",
}
MODEL_ORDER = list(DISPLAY_NAMES)


def load_forecasts(pred_dir: Path, split: str = "test") -> dict[str, Forecast]:
    fcs = {}
    for p in sorted(pred_dir.glob(f"*_{split}.npz")):
        fc = Forecast.load(p)
        fcs[fc.name] = fc
    return dict(sorted(fcs.items(), key=lambda kv: MODEL_ORDER.index(kv[0]) if kv[0] in MODEL_ORDER else 99))


def _common(fcs: dict[str, Forecast]) -> np.ndarray:
    origins = None
    for fc in fcs.values():
        origins = fc.origins if origins is None else np.intersect1d(origins, fc.origins)
    return origins


def _align(fc: Forecast, origins: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(fc.origins, origins)
    return fc.y_pred[pos]


def poisson_noise_floor(y_pred_best: np.ndarray) -> float:
    """Expected MAE of a perfect model if counts are Poisson with rate = the given predictions."""
    lam = np.clip(y_pred_best.ravel(), 1e-3, None)
    k = np.arange(0, int(lam.max() * 3 + 30))[:, None]
    return float((poisson.pmf(k, lam[None, :]) * np.abs(k - lam[None, :])).sum(0).mean())


DM_MODELS = ("hist_avg", "xgboost", "lstm", "cnn_lstm", "hybrid_ensemble", "hybrid_residual")


def diebold_mariano(err_a: np.ndarray, err_b: np.ndarray, lag: int = 48) -> tuple[float, float, float]:
    """Diebold-Mariano test of equal MAE for two models on the same origins.

    ``err_*`` are absolute errors with shape (N origins, ...). The loss differential is averaged per origin
    (over horizons and cells); its variance uses a Newey-West (Bartlett) estimator with ``lag`` origins
    (default one day), since neighbouring origins share target slots and daily error patterns.
    Returns (mean differential = MAE_a - MAE_b, DM statistic, two-sided p-value).
    """
    d = (err_a - err_b).reshape(len(err_a), -1).mean(1)
    n, dbar = len(d), d.mean()
    u = d - dbar
    var = u @ u / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    stat = dbar / np.sqrt(var / n)
    return float(dbar), float(stat), float(2 * student_t.sf(abs(stat), df=n - 1))


def compare(data: DemandData, fcs: dict[str, Forecast], horizon: int, slot_minutes: int,
            mape_min: float = 5.0) -> dict[str, pd.DataFrame]:
    origins = _common(fcs)
    cells = next(iter(fcs.values())).cells
    y = targets(data, origins, horizon, cells)                          # (N, H, C)
    tgt_ts = data.timestamps[(origins[:, None] + np.arange(1, horizon + 1)).ravel()].to_numpy().reshape(len(origins), horizon)
    hours = pd.DatetimeIndex(tgt_ts.ravel()).hour.to_numpy().reshape(len(origins), horizon)
    weekend = (pd.DatetimeIndex(tgt_ts.ravel()).dayofweek.to_numpy() >= 5).reshape(len(origins), horizon)

    overall, by_h, by_cell, by_hour, by_daytype = [], [], [], [], []
    for name, fc in fcs.items():
        p = _align(fc, origins)
        label = DISPLAY_NAMES.get(name, name)
        m = compute_metrics(y, p, mape_min)
        overall.append({"model": name, "label": label, **m,
                        "train_seconds": fc.meta.get("train_seconds"), "predict_seconds": fc.meta.get("predict_seconds")})
        for h in range(horizon):
            by_h.append({"model": name, "label": label, "h": h + 1, "minutes": (h + 1) * slot_minutes,
                         **compute_metrics(y[:, h], p[:, h], mape_min)})
        for j, c in enumerate(cells):
            mm = compute_metrics(y[:, :, j], p[:, :, j], mape_min)
            by_cell.append({"model": name, "cell": int(c), "MAE": mm["MAE"], "RMSE": mm["RMSE"], "WAPE": mm["WAPE"],
                            "mean_actual": float(y[:, :, j].mean())})
        for hr in range(24):
            sel = hours == hr
            mm = compute_metrics(y[sel], p[sel], mape_min)
            by_hour.append({"model": name, "hour": hr, "MAE": mm["MAE"], "RMSE": mm["RMSE"], "WAPE": mm["WAPE"]})
        for dname, sel in (("weekday", ~weekend), ("weekend", weekend)):
            mm = compute_metrics(y[sel], p[sel], mape_min)
            by_daytype.append({"model": name, "day_type": dname, **mm})

    overall = pd.DataFrame(overall)
    abs_err = {m: np.abs(_align(fcs[m], origins) - y) for m in DM_MODELS if m in fcs}
    names = list(abs_err)
    dm_rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            diff, stat, pval = diebold_mariano(abs_err[a], abs_err[b])
            dm_rows.append({"model_a": a, "model_b": b, "MAE_a_minus_b": diff, "DM_stat": stat, "p_value": pval})
    best = overall.sort_values("MAE").iloc[0]["model"]
    floor = poisson_noise_floor(_align(fcs[best], origins))
    overall.attrs["noise_floor_mae"] = floor
    return {"overall": overall, "by_horizon": pd.DataFrame(by_h), "by_cell": pd.DataFrame(by_cell),
            "by_hour": pd.DataFrame(by_hour), "by_daytype": pd.DataFrame(by_daytype),
            "noise_floor": pd.DataFrame([{"reference_model": best, "poisson_noise_floor_MAE": floor}]),
            "dm_test": pd.DataFrame(dm_rows)}
