"""Global XGBoost forecaster: one model per horizon h (direct multi-step strategy).

Replaces the old 3 quantiles x 4 steps x 20 zones = 240 boosters that only saw
demand at t-1. A single model per horizon learns across all active cells.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from ..features.tabular import TabularBuilder


class XGBForecaster:
    def __init__(self, params: dict, horizon: int, seed: int = 42):
        p = dict(params)
        self.n_estimators = int(p.pop("n_estimators"))
        self.early_stopping_rounds = int(p.pop("early_stopping_rounds"))
        self.params = {**p, "seed": seed, "nthread": -1}
        self.metric = self.params.setdefault("eval_metric", "rmse")
        self.horizon = horizon
        self.models: list[xgb.Booster] = []
        self.history: list[dict] = []
        self.feature_names: list[str] = []

    def fit(self, builder: TabularBuilder, train_origins, val_origins, verbose: bool = True) -> "XGBForecaster":
        self.models, self.history = [], []
        for h in range(1, self.horizon + 1):
            t0 = time.time()
            Xtr, ytr = builder.build(train_origins, h)
            Xva, yva = builder.build(val_origins, h)
            self.feature_names = list(Xtr.columns)
            dtr, dva = xgb.DMatrix(Xtr, label=ytr), xgb.DMatrix(Xva, label=yva)
            evals_result: dict = {}
            bst = xgb.train(self.params, dtr, num_boost_round=self.n_estimators,
                            evals=[(dtr, "train"), (dva, "val")], evals_result=evals_result,
                            early_stopping_rounds=self.early_stopping_rounds, verbose_eval=False)
            self.models.append(bst)
            self.history.append({"h": h, "best_iteration": int(bst.best_iteration),
                                 "metric": self.metric,
                                 "train_curve": evals_result["train"][self.metric], "val_curve": evals_result["val"][self.metric],
                                 "seconds": round(time.time() - t0, 1)})
            if verbose:
                print(f"  h={h}: best_iter={bst.best_iteration}, val_{self.metric}={evals_result['val'][self.metric][bst.best_iteration]:.4f}, "
                      f"rows={len(ytr):,}, {time.time() - t0:.0f}s")
        return self

    def predict(self, builder: TabularBuilder, origins) -> np.ndarray:
        """(N, H, C) predictions in trip counts (clipped at 0)."""
        C = len(builder.ctx.cells)
        out = np.zeros((len(origins), self.horizon, C), dtype=np.float32)
        for h, bst in enumerate(self.models, start=1):
            X, _ = builder.build(origins, h)
            p = bst.predict(xgb.DMatrix(X), iteration_range=(0, bst.best_iteration + 1))
            out[:, h - 1] = np.clip(p, 0, None).reshape(len(origins), C)
        return out

    def feature_importance(self, kind: str = "gain") -> pd.DataFrame:
        frames = []
        for h, bst in enumerate(self.models, start=1):
            s = pd.Series(bst.get_score(importance_type=kind), name=f"h{h}")
            frames.append(s)
        df = pd.concat(frames, axis=1).fillna(0)
        df = df / df.sum(axis=0)
        df["mean"] = df.mean(axis=1)
        return df.sort_values("mean", ascending=False).rename_axis("feature").reset_index()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for h, bst in enumerate(self.models, start=1):
            bst.save_model(directory / f"xgb_h{h}.json")
        (directory / "xgb_meta.json").write_text(json.dumps({
            "horizon": self.horizon, "feature_names": self.feature_names,
            "best_iterations": [m.best_iteration for m in self.models],
            "history": [{k: v for k, v in hh.items() if k not in ("train_curve", "val_curve")} for hh in self.history],
        }, indent=2))

    @classmethod
    def load(cls, directory: Path) -> "XGBForecaster":
        meta = json.loads((directory / "xgb_meta.json").read_text())
        obj = cls.__new__(cls)
        obj.horizon, obj.feature_names, obj.history = meta["horizon"], meta["feature_names"], meta["history"]
        obj.models = []
        for h, best in enumerate(meta["best_iterations"], start=1):
            bst = xgb.Booster()
            bst.load_model(directory / f"xgb_h{h}.json")
            bst.set_attr(best_iteration=str(best))
            obj.models.append(bst)
        return obj
