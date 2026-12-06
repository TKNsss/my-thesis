"""Hybrid CNN-LSTM + XGBoost models.

H1  weighted ensemble : ŷ = w_h · ŷ_CNN-LSTM + (1 - w_h) · ŷ_XGB, with w_h tuned on val per horizon.
H2  residual stacking : an XGBoost model learns r = y - ŷ_CNN-LSTM from [tabular features, ŷ_CNN-LSTM, ŷ_XGB];
                        ŷ = ŷ_CNN-LSTM + r̂.

Honest protocol (fixes the old in-sample residuals): CNN-LSTM and XGBoost are
trained on Jan–Apr. Their May (val) predictions are out-of-sample, so the hybrid
is fitted on May only (the last ``holdout_days`` of May for early stopping) and
scored once on June.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from ..features.tabular import TabularBuilder

# objective chosen on the May hold-out week (validation only): absolute error (MAE 1.483) beat
# pseudo-Huber (1.487) and squared error (1.504, stopped after 1-20 trees)
RESIDUAL_PARAMS = {"objective": "reg:absoluteerror", "eval_metric": "mae", "eta": 0.03, "max_depth": 4,
                   "min_child_weight": 100, "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist",
                   "lambda": 5.0}


def fit_ensemble_weights(y: np.ndarray, p_cnn: np.ndarray, p_xgb: np.ndarray, step: float = 0.05) -> np.ndarray:
    """Per-horizon weight of CNN-LSTM minimising MAE on validation."""
    grid = np.arange(0, 1 + 1e-9, step)
    weights = []
    for h in range(y.shape[1]):
        maes = [np.abs(w * p_cnn[:, h] + (1 - w) * p_xgb[:, h] - y[:, h]).mean() for w in grid]
        weights.append(float(grid[int(np.argmin(maes))]))
    return np.array(weights)


def apply_ensemble(weights: np.ndarray, p_cnn: np.ndarray, p_xgb: np.ndarray) -> np.ndarray:
    w = weights[None, :, None]
    return w * p_cnn + (1 - w) * p_xgb


class ResidualHybrid:
    def __init__(self, horizon: int, seed: int = 42, n_estimators: int = 3000, early_stopping_rounds: int = 100):
        self.horizon, self.seed = horizon, seed
        self.n_estimators, self.esr = n_estimators, early_stopping_rounds
        self.models: list[xgb.Booster] = []

    @staticmethod
    def _features(builder: TabularBuilder, origins, h, p_cnn_h, p_xgb_h):
        X, y = builder.build(origins, h)
        X["cnn_lstm_pred"] = p_cnn_h.ravel()
        X["xgb_pred"] = p_xgb_h.ravel()
        X["cnn_minus_xgb"] = X["cnn_lstm_pred"] - X["xgb_pred"]
        return X, y

    def fit(self, builder, origins, p_cnn, p_xgb, holdout_mask: np.ndarray, verbose=True) -> "ResidualHybrid":
        self.models, self.history = [], []
        params = {**RESIDUAL_PARAMS, "seed": self.seed}
        for h in range(1, self.horizon + 1):
            X, y = self._features(builder, origins, h, p_cnn[:, h - 1], p_xgb[:, h - 1])
            r = y - X["cnn_lstm_pred"].to_numpy()
            rows_hold = np.repeat(holdout_mask, p_cnn.shape[2])
            dfit = xgb.DMatrix(X[~rows_hold], label=r[~rows_hold])
            dval = xgb.DMatrix(X[rows_hold], label=r[rows_hold])
            bst = xgb.train(params, dfit, self.n_estimators, evals=[(dval, "holdout")],
                            early_stopping_rounds=self.esr, verbose_eval=False)
            self.models.append(bst)
            self.history.append({"h": h, "best_iteration": int(bst.best_iteration)})
            if verbose:
                print(f"  residual h={h}: best_iter={bst.best_iteration}, fit rows={int((~rows_hold).sum()):,}")
        return self

    def predict(self, builder, origins, p_cnn, p_xgb) -> np.ndarray:
        out = np.zeros_like(p_cnn)
        for h, bst in enumerate(self.models, start=1):
            X, _ = self._features(builder, origins, h, p_cnn[:, h - 1], p_xgb[:, h - 1])
            r = bst.predict(xgb.DMatrix(X), iteration_range=(0, bst.best_iteration + 1))
            out[:, h - 1] = np.clip(p_cnn[:, h - 1] + r.reshape(p_cnn.shape[0], -1), 0, None)
        return out

    def save(self, directory: Path, weights: np.ndarray) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for h, bst in enumerate(self.models, start=1):
            bst.save_model(directory / f"residual_h{h}.json")
        (directory / "hybrid_meta.json").write_text(json.dumps(
            {"ensemble_weights_cnn_lstm": weights.tolist(), "residual": self.history}, indent=2))

    @classmethod
    def load(cls, directory: Path) -> tuple["ResidualHybrid", np.ndarray]:
        meta = json.loads((directory / "hybrid_meta.json").read_text())
        obj = cls(len(meta["residual"]))
        for h, m in enumerate(meta["residual"], start=1):
            bst = xgb.Booster()
            bst.load_model(directory / f"residual_h{h}.json")
            bst.set_attr(best_iteration=str(m["best_iteration"]))
            obj.models.append(bst)
        return obj, np.array(meta["ensemble_weights_cnn_lstm"])
