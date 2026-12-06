"""Result figures for the experiments chapter."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.figures import _save, plt
from .evaluate import DISPLAY_NAMES

HIGHLIGHT = {"xgboost": "#4C72B0", "cnn_lstm": "#DD8452", "hybrid_residual": "#C44E52",
             "hybrid_ensemble": "#8172B3", "lstm": "#937860", "hist_avg": "#55A868"}


def _color(name):
    return HIGHLIGHT.get(name, "#AAAAAA")


def plot_overall(overall: pd.DataFrame, metric="MAE", noise_floor=None, path=None):
    df = overall.sort_values(metric, ascending=False)
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(df) + 1.2))
    ax.barh(df.label, df[metric], color=[_color(m) for m in df.model])
    for y, v in enumerate(df[metric]):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=8)
    if noise_floor is not None and metric == "MAE":
        ax.axvline(noise_floor, color="black", ls="--", lw=1, label=f"Poisson noise floor ≈ {noise_floor:.3f}")
        ax.legend(loc="lower right")
    ax.set_xlabel(f"{metric} (trips per cell per 30 min, test = June 2016)")
    ax.set_title(f"Model comparison — {metric}")
    return _save(fig, path)


def plot_by(df: pd.DataFrame, x: str, metric="MAE", models=None, path=None, title=None, xlabel=None):
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, g in df.groupby("model", sort=False):
        if models and name not in models:
            continue
        ax.plot(g[x], g[metric], marker="o", ms=3, label=DISPLAY_NAMES.get(name, name), color=_color(name),
                lw=2 if name in HIGHLIGHT else 1)
    ax.set_xlabel(xlabel or x); ax.set_ylabel(metric); ax.set_title(title or f"{metric} by {x}"); ax.legend(fontsize=8)
    return _save(fig, path)


def plot_cell_error_map(by_cell: pd.DataFrame, model: str, grid, metric="WAPE", path=None):
    m = np.full((grid.rows, grid.cols), np.nan)
    for _, r in by_cell[by_cell.model == model].iterrows():
        m[int(r.cell) // grid.cols, int(r.cell) % grid.cols] = r[metric]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    im = ax.imshow(m, origin="lower", cmap="RdYlGn_r")
    for (rr, cc), v in np.ndenumerate(m):
        if not np.isnan(v):
            ax.text(cc, rr, f"{v:.0f}", ha="center", va="center", fontsize=7)
    ax.grid(False); ax.set_xlabel("col (west → east)"); ax.set_ylabel("row (south → north)")
    ax.set_title(f"{DISPLAY_NAMES.get(model, model)} — {metric} (%) per cell"); fig.colorbar(im, ax=ax)
    return _save(fig, path)


def plot_series(timestamps, y_true, preds: dict[str, np.ndarray], title: str, path=None):
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(timestamps, y_true, color="black", lw=1.2, label="actual")
    for name, p in preds.items():
        ax.plot(timestamps, p, lw=1.3, label=DISPLAY_NAMES.get(name, name), color=_color(name))
    ax.set_ylabel("pickups / 30 min"); ax.set_title(title); ax.legend(fontsize=8, ncol=4)
    return _save(fig, path)


def plot_feature_importance(imp: pd.DataFrame, top=15, path=None):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * top + 1))
    ax.barh(d.feature, 100 * d["mean"], color="#4C72B0")
    ax.set_xlabel("share of total gain (%) — mean over horizons"); ax.set_title("XGBoost feature importance")
    return _save(fig, path)


def plot_learning_curves(history: dict, title: str, path=None):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(history["train_loss"], label="train"); ax.plot(history["val_loss"], label="val")
    if "best_epoch" in history:
        ax.axvline(history["best_epoch"], color="green", ls="--", label="best epoch")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss (MSE, scaled)"); ax.set_title(title); ax.legend()
    return _save(fig, path)
