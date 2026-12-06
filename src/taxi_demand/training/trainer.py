"""ONE PyTorch trainer for every deep model (replaces the 4 copied trainers of the old notebook)."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from ..features.sequences import SequenceData


def make_optimizer(name: str, params, lr: float, weight_decay: float):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "radam":
        return torch.optim.RAdam(params, lr=lr, weight_decay=weight_decay)
    if name in ("sgd", "sgdm"):
        return torch.optim.SGD(params, lr=lr * 10, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name}")


def masked_loss(rate: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, kind: str) -> torch.Tensor:
    """Loss over active cells only. 'poisson' = Poisson NLL (count data), 'mse' = squared error."""
    if kind == "poisson":
        per = rate - y * torch.log(rate + 1e-6)
    else:
        per = (rate - y) ** 2
    w = mask.expand_as(per)
    return (per * w).sum() / w.sum()


class Trainer:
    def __init__(self, model: nn.Module, seq: SequenceData, hp: dict, loss: str = "poisson", seed: int = 42):
        self.model, self.seq, self.hp, self.loss_kind, self.seed = model.to(seq.device), seq, hp, loss, seed
        self.history: dict = {"train_loss": [], "val_loss": [], "val_mae": [], "lr": []}

    def _epoch(self, origins: np.ndarray, train: bool, opt=None, batch_size: int = 64):
        self.model.train(train)
        order = np.random.permutation(origins) if train else origins
        total, total_mae, n = 0.0, 0.0, 0
        mask = self.seq.mask
        with torch.set_grad_enabled(train):
            for i in range(0, len(order), batch_size):
                xs, xp, xe, y = self.seq.batch(order[i:i + batch_size])
                rate = self.model(xs, xp, xe)
                loss = masked_loss(rate, y, mask, self.loss_kind)
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    opt.step()
                b = len(y)
                total += loss.item() * b
                w = mask.expand_as(y)
                total_mae += (((rate - y).abs() * w).sum() / w.sum()).item() * b
                n += b
        return total / n, total_mae / n

    def fit(self, train_origins: np.ndarray, val_origins: np.ndarray, verbose: bool = True) -> dict:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        hp = self.hp
        opt = make_optimizer(hp.get("optimizer", "adamw"), self.model.parameters(), float(hp["lr"]), float(hp["weight_decay"]))
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, int(hp["patience"]) // 3))
        best, best_state, bad = float("inf"), None, 0
        t0 = time.time()
        for epoch in range(int(hp["epochs"])):
            tr_loss, _ = self._epoch(train_origins, True, opt, int(hp["batch_size"]))
            va_loss, va_mae = self._epoch(val_origins, False, batch_size=512)
            sched.step(va_loss)
            for k, v in (("train_loss", tr_loss), ("val_loss", va_loss), ("val_mae", va_mae), ("lr", opt.param_groups[0]["lr"])):
                self.history[k].append(v)
            improved = va_loss < best - 1e-5
            if improved:
                best, best_state, bad = va_loss, copy.deepcopy(self.model.state_dict()), 0
                self.history["best_epoch"] = epoch
            else:
                bad += 1
            if verbose:
                print(f"  epoch {epoch:3d}  train {tr_loss:.4f}  val {va_loss:.4f}  val_MAE {va_mae:.4f}  "
                      f"lr {opt.param_groups[0]['lr']:.1e} {'*' if improved else ''}")
            if bad >= int(hp["patience"]):
                break
        self.model.load_state_dict(best_state)
        self.history["train_seconds"] = round(time.time() - t0, 1)
        return self.history

    @torch.no_grad()
    def predict(self, origins: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Expected pickups, (N, Hz, H, W) numpy."""
        self.model.eval()
        out = []
        for i in range(0, len(origins), batch_size):
            xs, xp, xe, _ = self.seq.batch(origins[i:i + batch_size])
            out.append(self.model(xs, xp, xe).cpu().numpy())
        return np.concatenate(out)
