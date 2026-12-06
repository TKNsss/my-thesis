"""Error metrics in real trip counts.

MAE  = mean |y - ŷ|
RMSE = sqrt(mean (y - ŷ)^2)
WAPE = sum |y - ŷ| / sum y          (robust to zero demand)
MAPE = mean |y - ŷ| / y  over y >= threshold only (plain MAPE explodes on zeros)
R²   = 1 - SSE / SST
"""
from __future__ import annotations

import numpy as np


def compute_metrics(y_true, y_pred, mape_min_actual: float = 5.0) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    e = p - y
    mask = y >= mape_min_actual
    sst = ((y - y.mean()) ** 2).sum()
    return {
        "MAE": float(np.abs(e).mean()),
        "RMSE": float(np.sqrt((e ** 2).mean())),
        "WAPE": float(100 * np.abs(e).sum() / max(y.sum(), 1e-9)),
        "MAPE": float(100 * (np.abs(e[mask]) / y[mask]).mean()) if mask.any() else float("nan"),
        "R2": float(1 - (e ** 2).sum() / sst) if sst > 0 else float("nan"),
        "n": int(y.size),
    }
