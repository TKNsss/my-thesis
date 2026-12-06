"""Load trained artifacts once and forecast from any origin slot (used by the web app)."""
from __future__ import annotations

import time
from functools import cached_property

import numpy as np
import pandas as pd

from ..config import Config, load_config
from ..data.processed import load_processed
from ..evaluation.protocol import WEEK, grid_to_cells
from ..models import baselines


class Predictor:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.data = load_processed(self.cfg)
        self.H = int(self.cfg["forecast"]["horizon"])
        self.cells = self.data.active_cells
        self.mdir = self.cfg.artifacts_dir / "models"

    # ---- lazily loaded models ------------------------------------------------
    @cached_property
    def builder(self):
        from ..training.run import _tabular
        return _tabular(self.cfg, self.data)

    @cached_property
    def ha_table(self):
        return baselines.historical_average_table(self.data, self.cfg.slots_per_day)

    @cached_property
    def xgb(self):
        from ..models.xgb import XGBForecaster
        return XGBForecaster.load(self.mdir / "xgb")

    def _deep(self, name):
        from ..training.deep import load_deep
        return load_deep(self.mdir / f"{name}.pt", self.data, self.cfg["special_days"], self.cfg.slots_per_day)

    @cached_property
    def cnn_lstm(self):
        return self._deep("cnn_lstm")

    @cached_property
    def lstm(self):
        return self._deep("lstm")

    @cached_property
    def hybrid(self):
        from ..models.hybrid import ResidualHybrid
        return ResidualHybrid.load(self.mdir / "hybrid")

    # ---- API -----------------------------------------------------------------
    def available_models(self) -> list[str]:
        out = ["naive", "seasonal_day", "seasonal_week", "hist_avg"]
        if (self.mdir / "xgb" / "xgb_meta.json").exists():
            out.append("xgboost")
        out += [m for m in ("lstm", "cnn_lstm") if (self.mdir / f"{m}.pt").exists()]
        if (self.mdir / "hybrid" / "hybrid_meta.json").exists() and "cnn_lstm" in out and "xgboost" in out:
            out += ["hybrid_ensemble", "hybrid_residual"]
        return out

    def origin_index(self, ts) -> int:
        """Index of the slot that contains ``ts`` (the last observed slot)."""
        i = int(self.data.timestamps.searchsorted(pd.Timestamp(ts), side="right")) - 1
        if i < WEEK or i + self.H >= len(self.data.timestamps):
            raise ValueError("origin outside the supported range (needs 1 week of history and H future slots)")
        return i

    def _predict(self, model: str, o: np.ndarray) -> np.ndarray:
        d, H, c = self.data, self.H, self.cells
        if model == "naive":
            return baselines.naive(d, o, H, c)
        if model == "seasonal_day":
            return baselines.seasonal_naive(d, o, H, c, 48)
        if model == "seasonal_week":
            return baselines.seasonal_naive(d, o, H, c, WEEK)
        if model == "hist_avg":
            return baselines.historical_average(d, o, H, c, self.ha_table, self.cfg.slots_per_day)
        if model == "xgboost":
            return self.xgb.predict(self.builder, o)
        if model in ("cnn_lstm", "lstm"):
            return grid_to_cells(getattr(self, model).predict(o), c)
        if model in ("hybrid_ensemble", "hybrid_residual"):
            from ..models.hybrid import apply_ensemble
            pc, px = self._predict("cnn_lstm", o), self._predict("xgboost", o)
            res, w = self.hybrid
            return apply_ensemble(w, pc, px) if model == "hybrid_ensemble" else res.predict(self.builder, o, pc, px)
        raise ValueError(f"unknown model {model}")

    NEEDS = {"hist_avg": ("ha_table",), "xgboost": ("builder", "xgb"), "lstm": ("lstm",), "cnn_lstm": ("cnn_lstm",),
             "hybrid_ensemble": ("builder", "xgb", "cnn_lstm", "hybrid"),
             "hybrid_residual": ("builder", "xgb", "cnn_lstm", "hybrid")}

    def warm_up(self, models=None) -> None:
        """Load models (and the feature builder) up front so latency measures inference only."""
        for m in models or self.available_models():
            for attr in self.NEEDS.get(m, ()):
                getattr(self, attr)

    def forecast(self, ts, model: str) -> dict:
        o = self.origin_index(ts)
        self.warm_up([model])
        t0 = time.perf_counter()
        pred = self._predict(model, np.array([o]))[0]                  # (H, C)
        latency = (time.perf_counter() - t0) * 1000
        flat = self.data.pickups.reshape(len(self.data.pickups), -1)
        actual = flat[o + 1:o + 1 + self.H][:, self.cells]
        return {
            "origin": str(self.data.timestamps[o]),
            "targets": [str(self.data.timestamps[o + h]) for h in range(1, self.H + 1)],
            "cells": self.cells.tolist(),
            "pred": np.round(pred, 3).tolist(),
            "actual": actual.astype(int).tolist(),
            "latency_ms": round(latency, 2),
        }
