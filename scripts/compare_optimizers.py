"""Small experiment: CNN-LSTM trained with different optimizers (validation MAE).

Usage:  python scripts/compare_optimizers.py [max_epochs]
Writes artifacts/metrics/optimizer_comparison.csv
"""
from __future__ import annotations

import sys

import pandas as pd

from taxi_demand.config import load_config
from taxi_demand.data.processed import load_processed
from taxi_demand.training.deep import train_deep


def main(max_epochs: int = 20) -> None:
    cfg, rows = load_config(), []
    data = load_processed(cfg)
    for opt in ("adam", "adamw", "radam", "sgdm"):
        print(f"=== {opt} ===")
        _, hist = train_deep(cfg, data, "cnn_lstm", {"optimizer": opt, "epochs": max_epochs}, save=False)
        b = hist["best_epoch"]
        rows.append({"optimizer": opt, "val_mae": hist["val_mae"][b], "val_loss": hist["val_loss"][b],
                     "best_epoch": b, "epochs_run": len(hist["val_loss"]), "train_seconds": hist["train_seconds"]})
    df = pd.DataFrame(rows)
    df.to_csv(cfg.artifact("metrics", "optimizer_comparison.csv"), index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
