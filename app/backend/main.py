"""FastAPI backend for the taxi-demand web app.

Serves precomputed analysis/metrics/test predictions from artifacts/app/ and runs
live inference through taxi_demand.inference.Predictor.

Run:  uvicorn app.backend.main:app --reload --port 8000     (from the project root)
"""
from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.backend import simulation
from taxi_demand.config import load_config

CFG = load_config()
APP_DIR = CFG.artifacts_dir / "app"
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


class Store:
    """Precomputed artifacts, loaded once at start-up."""

    def __init__(self, directory: Path):
        if not (directory / "meta.json").exists():
            raise RuntimeError(f"{directory} is empty - run `python scripts/export_for_app.py` first")
        self.meta = json.loads((directory / "meta.json").read_text())
        self.eda = json.loads((directory / "eda.json").read_text())
        self.metrics = json.loads((directory / "metrics.json").read_text())
        self.intervals = json.loads((directory / "intervals.json").read_text())
        z = np.load(directory / "predictions_test.npz")
        self.origins = z["origins"]
        self.origin_ts = pd.DatetimeIndex(z["origin_ts"].view("datetime64[ns]"))
        self.cells = z["cells"].astype(int)
        self.y_true = z["y_true"].astype(np.float32)                         # (N, H, C)
        self.preds = {k[5:]: z[k].astype(np.float32) for k in z.files if k.startswith("pred_")}
        self.cell_pos = {int(c): j for j, c in enumerate(self.cells)}
        self.slot = pd.Timedelta(minutes=self.meta["slot_minutes"])

    def origin_pos(self, ts: str | None) -> int:
        if ts is None:
            return 0
        t = pd.Timestamp(ts)
        i = int(self.origin_ts.searchsorted(t, side="right")) - 1
        return int(np.clip(i, 0, len(self.origin_ts) - 1))

    def model(self, name: str) -> np.ndarray:
        if name not in self.preds:
            raise HTTPException(404, f"unknown model '{name}', available: {list(self.preds)}")
        return self.preds[name]

    def band(self, name: str, h: int) -> tuple[float, float]:
        iv = self.intervals.get(name)
        return (iv["q10"][h], iv["q90"][h]) if iv else (0.0, 0.0)


STATE: dict[str, Store] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["store"] = Store(APP_DIR)
    # load the models for live inference in the background so start-up stays fast
    threading.Thread(target=lambda: predictor().warm_up(), daemon=True).start()
    yield


app = FastAPI(title="NYC Taxi Demand Forecasting API",
              description="XGBoost, CNN-LSTM and hybrid spatio-temporal taxi demand forecasts (DATN)",
              version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def store() -> Store:
    return STATE["store"]


_PRED_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _make_predictor():
    from taxi_demand.inference.predictor import Predictor
    return Predictor(CFG)


def predictor():
    with _PRED_LOCK:            # warm-up thread and first request must share one instance
        return _make_predictor()


# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    s = store()
    return {"status": "ok", "models": list(s.preds), "origins": len(s.origins)}


@app.get("/api/meta")
def meta():
    return store().meta


@app.get("/api/eda")
def eda():
    return store().eda


@app.get("/api/metrics")
def metrics():
    return store().metrics


@app.get("/api/demand")
def demand(model: str = "hybrid_residual", h: int = Query(1, ge=1, le=4), ts: str | None = None,
           i: int | None = Query(None, ge=0, description="origin position (alternative to ts)")):
    """Actual vs predicted pickups in every active cell for target slot origin+h."""
    s = store()
    i = s.origin_pos(ts) if i is None else min(i, len(s.origins) - 1)
    k = h - 1
    p = s.model(model)[i, k]
    y = s.y_true[i, k]
    lo, hi = s.band(model, k)
    origin = s.origin_ts[i]
    return {
        "model": model, "h": h, "i": i, "n_origins": len(s.origins), "origin": str(origin), "target": str(origin + h * s.slot),
        "cells": [{"cell": int(c), "actual": float(y[j]), "pred": round(float(p[j]), 3),
                   "error": round(float(p[j] - y[j]), 3),
                   "lower": round(max(0.0, float(p[j] + lo)), 3), "upper": round(float(p[j] + hi), 3)}
                  for j, c in enumerate(s.cells)],
        "total_actual": float(y.sum()), "total_pred": round(float(p.sum()), 2),
        "mae": round(float(np.abs(p - y).mean()), 4),
    }


@app.get("/api/cells/{cell}/series")
def cell_series(cell: int, models: str = "xgboost,cnn_lstm,hybrid_residual", h: int = Query(1, ge=1, le=4),
                start: str | None = None, days: float = Query(3, gt=0, le=31)):
    s = store()
    if cell not in s.cell_pos:
        raise HTTPException(404, f"cell {cell} is not an active cell")
    j, k = s.cell_pos[cell], h - 1
    i0 = s.origin_pos(start)
    i1 = min(len(s.origins), i0 + int(days * 24 * 60 / s.meta["slot_minutes"]))
    out = {"cell": cell, "h": h, "targets": [str(t + h * s.slot) for t in s.origin_ts[i0:i1]],
           "actual": s.y_true[i0:i1, k, j].astype(int).tolist(), "models": {}}
    for m in [m for m in models.split(",") if m]:
        p = s.model(m)[i0:i1, k, j]
        lo, hi = s.band(m, k)
        out["models"][m] = {"pred": np.round(p, 3).tolist(),
                            "lower": np.round(np.clip(p + lo, 0, None), 3).tolist(),
                            "upper": np.round(p + hi, 3).tolist(),
                            "mae": round(float(np.abs(p - s.y_true[i0:i1, k, j]).mean()), 4)}
    return out


@app.get("/api/timeline")
def timeline(model: str = "hybrid_residual", h: int = Query(1, ge=1, le=4)):
    """Total pickups over all active cells: actual vs predicted, every test slot."""
    s = store()
    p = s.model(model)[:, h - 1].sum(axis=1)
    y = s.y_true[:, h - 1].sum(axis=1)
    return {"targets": [str(t + h * s.slot) for t in s.origin_ts], "actual": y.astype(int).tolist(),
            "pred": np.round(p, 2).tolist()}


class ForecastRequest(BaseModel):
    ts: str = Field(..., examples=["2016-06-15 17:00"])
    model: str = Field("hybrid_residual")
    top_n: int = Field(10, ge=1, le=36)


@app.post("/api/forecast")
def forecast(req: ForecastRequest):
    """Live inference: forecast the next 4 slots from the given 'current time'."""
    pr = predictor()
    if req.model not in pr.available_models():
        raise HTTPException(404, f"model '{req.model}' not available: {pr.available_models()}")
    try:
        res = pr.forecast(req.ts, req.model)
    except ValueError as e:
        raise HTTPException(422, str(e))
    pred = np.array(res["pred"])                     # (H, C)
    nxt = pred.sum(axis=0)
    order = np.argsort(-nxt)[: req.top_n]
    res["top_cells"] = [{"cell": res["cells"][j], "pred_next_2h": round(float(nxt[j]), 2),
                         "actual_next_2h": int(np.array(res["actual"])[:, j].sum())} for j in order]
    res["model"] = req.model
    return res


app.include_router(simulation.router)


# ---- serve the built React app (npm run build) ---------------------------------
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = FRONTEND_DIST / path
        return FileResponse(f if path and f.is_file() else FRONTEND_DIST / "index.html")
