"""Training entry points for the deep models (registered into training.run.TRAINERS)."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from ..config import Config, set_seed
from ..data.processed import DemandData
from ..evaluation.protocol import Forecast, grid_to_cells, split_origins
from ..features.sequences import SequenceData, SeqScaler
from ..models.cnn_lstm import CNNLSTM
from ..models.lstm import LSTMOnly
from .run import _pred_dir, _report, register
from .trainer import Trainer

ARCH = {"cnn_lstm": CNNLSTM, "lstm": LSTMOnly}
ARCH_KEYS = {"conv_channels", "embed_dim", "lstm_hidden", "lstm_layers", "dropout"}


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_model(name: str, hp: dict, rows: int, cols: int, horizon: int, n_ext: int):
    kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in hp.items() if k in ARCH_KEYS}
    return ARCH[name](rows=rows, cols=cols, horizon=horizon, n_ext=n_ext, **kwargs)


def train_deep(cfg: Config, data: DemandData, name: str, hp_override: dict | None = None,
               tag: str | None = None, save: bool = True) -> tuple[Trainer, dict]:
    set_seed(cfg.seed)
    hp = {**cfg[name], **(hp_override or {})}
    H, L = int(cfg["forecast"]["horizon"]), int(cfg["forecast"]["lookback"])
    scaler = SeqScaler.fit(data)
    seq = SequenceData(data, scaler, L, H, cfg["special_days"], cfg.slots_per_day, device())
    model = build_model(name, hp, data.grid.rows, data.grid.cols, H, seq.n_ext)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  {name}: {n_params:,} parameters on {seq.device}, optimizer={hp.get('optimizer')}, loss={hp.get('loss', 'poisson')}")
    trainer = Trainer(model, seq, hp, loss=hp.get("loss", "poisson"), seed=cfg.seed)
    tr, va = split_origins(data, "train", H), split_origins(data, "val", H)
    hist = trainer.fit(tr, va)
    hist["n_params"] = n_params
    if not save:
        return trainer, hist

    out_name = tag or name
    mdir = cfg.artifacts_dir / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": name, "hp": hp, "scaler": scaler.to_dict(),
                "rows": data.grid.rows, "cols": data.grid.cols, "horizon": H, "lookback": L, "n_ext": seq.n_ext},
               mdir / f"{out_name}.pt")
    with open(cfg.artifact("metrics", f"{out_name}_history.json"), "w") as f:
        json.dump(hist, f)
    cells = data.active_cells
    for split in ("train", "val", "test"):
        o = split_origins(data, split, H)
        t0 = time.time()
        pred = grid_to_cells(trainer.predict(o), cells)
        fc = Forecast(out_name, split, o, pred, cells,
                      meta={"train_seconds": hist["train_seconds"], "predict_seconds": round(time.time() - t0, 3),
                            "n_params": n_params})
        fc.save(_pred_dir(cfg))
        if split != "train":
            _report(out_name, data, fc, H)
    return trainer, hist


def load_deep(path, data: DemandData, special_days, slots_per_day: int) -> Trainer:
    ck = torch.load(path, map_location=device(), weights_only=False)
    seq = SequenceData(data, SeqScaler.from_dict(ck["scaler"]), ck["lookback"], ck["horizon"],
                       special_days, slots_per_day, device())
    model = build_model(ck["arch"], ck["hp"], ck["rows"], ck["cols"], ck["horizon"], ck["n_ext"])
    model.load_state_dict(ck["state_dict"])
    return Trainer(model, seq, ck["hp"])


@register("cnn_lstm")
def _cnn_lstm(cfg, data):
    train_deep(cfg, data, "cnn_lstm")


@register("lstm")
def _lstm(cfg, data):
    train_deep(cfg, data, "lstm")
