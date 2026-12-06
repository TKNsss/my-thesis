"""Train any model by name and save its forecasts on val + test in a common format."""
from __future__ import annotations

import json
import time

import numpy as np

from ..config import Config, set_seed
from ..data.processed import DemandData
from ..evaluation.metrics import compute_metrics
from ..evaluation.protocol import Forecast, split_origins, targets


def _pred_dir(cfg: Config):
    return cfg.artifacts_dir / "predictions"


def _report(name: str, data: DemandData, fc: Forecast, H: int) -> None:
    y = targets(data, fc.origins, H, fc.cells)
    m = compute_metrics(y, fc.y_pred)
    print(f"  [{name} / {fc.split}] MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} WAPE={m['WAPE']:.2f}% R2={m['R2']:.3f}")


def train_baselines(cfg: Config, data: DemandData) -> None:
    from ..models.baselines import BASELINES, historical_average_table

    H, cells = int(cfg["forecast"]["horizon"]), data.active_cells
    table = historical_average_table(data, cfg.slots_per_day)
    for name, fn in BASELINES.items():
        for split in ("val", "test"):
            o = split_origins(data, split, H)
            t0 = time.time()
            pred = fn(data, o, H, cells, table=table, slots_per_day=cfg.slots_per_day)
            fc = Forecast(name, split, o, pred, cells, meta={"train_seconds": 0.0,
                                                               "predict_seconds": round(time.time() - t0, 3)})
            fc.save(_pred_dir(cfg))
            _report(name, data, fc, H)


def _tabular(cfg: Config, data: DemandData):
    from ..features.tabular import FeatureContext, TabularBuilder

    ctx = FeatureContext.build(data, cfg.slots_per_day, cfg["special_days"],
                               cfg.artifacts_dir / "analysis" / "cell_clusters.json")
    return TabularBuilder(data, ctx)


def train_xgb(cfg: Config, data: DemandData) -> None:
    from ..models.xgb import XGBForecaster

    set_seed(cfg.seed)
    H = int(cfg["forecast"]["horizon"])
    builder = _tabular(cfg, data)
    tr, va = split_origins(data, "train", H), split_origins(data, "val", H)
    t0 = time.time()
    model = XGBForecaster(cfg["xgb"], H, seed=cfg.seed).fit(builder, tr, va)
    train_s = time.time() - t0
    model_dir = cfg.artifacts_dir / "models" / "xgb"
    model.save(model_dir)
    imp = model.feature_importance()
    imp.to_csv(cfg.artifact("metrics", "xgb_feature_importance.csv"), index=False)
    with open(cfg.artifact("metrics", "xgb_history.json"), "w") as f:
        json.dump(model.history, f)
    print("  top features:", ", ".join(imp.feature.head(8)))
    for split in ("val", "test"):
        o = split_origins(data, split, H)
        t0 = time.time()
        pred = model.predict(builder, o)
        fc = Forecast("xgboost", split, o, pred, builder.ctx.cells,
                      meta={"train_seconds": round(train_s, 1), "predict_seconds": round(time.time() - t0, 3)})
        fc.save(_pred_dir(cfg))
        _report("xgboost", data, fc, H)


def train_hybrid(cfg: Config, data: DemandData) -> None:
    """Fit H1 (weighted ensemble) and H2 (residual stacking) on out-of-sample May predictions."""
    from ..models.hybrid import ResidualHybrid, apply_ensemble, fit_ensemble_weights

    H = int(cfg["forecast"]["horizon"])
    pdir = _pred_dir(cfg)
    try:
        fc = {(m, s): Forecast.load(pdir / f"{m}_{s}.npz") for m in ("cnn_lstm", "xgboost") for s in ("val", "test")}
    except FileNotFoundError as e:
        raise SystemExit(f"train xgb and cnn_lstm first ({e})")
    for s in ("val", "test"):
        assert np.array_equal(fc["cnn_lstm", s].origins, fc["xgboost", s].origins)
    o_va, o_te = fc["cnn_lstm", "val"].origins, fc["cnn_lstm", "test"].origins
    cells = fc["cnn_lstm", "val"].cells
    y_va = targets(data, o_va, H, cells)

    t0 = time.time()
    w = fit_ensemble_weights(y_va, fc["cnn_lstm", "val"].y_pred, fc["xgboost", "val"].y_pred)
    print(f"  H1 ensemble weights (CNN-LSTM share per horizon): {w}")
    builder = _tabular(cfg, data)
    hold_days = int(cfg["hybrid"]["residual_val_holdout_days"])
    holdout = data.timestamps[o_va + 1] >= data.timestamps[o_va[-1] + 1].normalize() - np.timedelta64(hold_days - 1, "D")
    res = ResidualHybrid(H, seed=cfg.seed).fit(builder, o_va, fc["cnn_lstm", "val"].y_pred, fc["xgboost", "val"].y_pred,
                                                np.asarray(holdout))
    hybrid_s = time.time() - t0
    res.save(cfg.artifacts_dir / "models" / "hybrid", w)
    base_s = fc["cnn_lstm", "test"].meta.get("train_seconds", 0) + fc["xgboost", "test"].meta.get("train_seconds", 0)

    for split, o in (("val", o_va), ("test", o_te)):
        pc, px = fc["cnn_lstm", split].y_pred, fc["xgboost", split].y_pred
        meta = {"train_seconds": round(base_s + hybrid_s, 1)}
        for name, pred in (("hybrid_ensemble", apply_ensemble(w, pc, px)),
                           ("hybrid_residual", res.predict(builder, o, pc, px))):
            out = Forecast(name, split, o, pred, cells, meta=meta)
            out.save(pdir)
            note = " (fitted on val)" if split == "val" else ""
            print(f"  {name}{note}:", end="")
            _report(name, data, out, H)


TRAINERS = {"baselines": train_baselines, "xgb": train_xgb, "hybrid": train_hybrid}


def register(name):
    def deco(fn):
        TRAINERS[name] = fn
        return fn
    return deco


def run(cfg: Config, data: DemandData, name: str) -> None:
    np.set_printoptions(suppress=True)
    print(f"=== training {name} ===")
    TRAINERS[name](cfg, data)
