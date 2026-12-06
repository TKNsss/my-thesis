"""Tensor batches for the deep models (CNN-LSTM, LSTM).

For a forecast origin t the model receives
  x_seq : last L frames  [t-L+1 .. t], channels = (pickups, dropoffs)      -> (L, 2, H, W)
  x_per : periodic frames for every target slot: pickups at t+h-48 (yesterday)
          and t+h-336 (last week), h = 1..Hz                              -> (2*Hz, H, W)
  x_ext : calendar features of the target slots                          -> (Hz * F,)
and predicts pickups at t+1 .. t+Hz                                      -> (Hz, H, W)

Inputs are log1p-transformed and standardised with TRAIN statistics only.
Everything lives on the GPU; batches are gathered by index arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..data.processed import DemandData
from ..evaluation.protocol import DAY, WEEK
from .calendar import CALENDAR_COLS, calendar_features


@dataclass
class SeqScaler:
    mean: np.ndarray   # per channel, on log1p scale
    std: np.ndarray

    @classmethod
    def fit(cls, data: DemandData) -> "SeqScaler":
        x = np.log1p(data.tensor[data.splits["train"]].astype(np.float32))
        return cls(x.mean(axis=(0, 2, 3)), x.std(axis=(0, 2, 3)) + 1e-6)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["mean"], np.float32), np.array(d["std"], np.float32))


class SequenceData:
    def __init__(self, data: DemandData, scaler: SeqScaler, lookback: int, horizon: int,
                 special_days, slots_per_day: int, device: str):
        self.L, self.Hz, self.device = lookback, horizon, device
        x = np.log1p(data.tensor.astype(np.float32))
        x = (x - scaler.mean[None, :, None, None]) / scaler.std[None, :, None, None]
        self.x = torch.tensor(x, device=device)                                # (T, 2, H, W) scaled
        self.y = torch.tensor(data.pickups.astype(np.float32), device=device)  # (T, H, W) counts
        cal = calendar_features(data.timestamps, special_days, slots_per_day)[CALENDAR_COLS]
        self.cal = torch.tensor(cal.to_numpy(np.float32), device=device)       # (T, F)
        self.mask = torch.tensor(data.active.astype(np.float32), device=device)
        self.n_ext = horizon * len(CALENDAR_COLS)

    def batch(self, origins: np.ndarray):
        t = torch.as_tensor(origins, device=self.device)
        seq_idx = t[:, None] + torch.arange(-self.L + 1, 1, device=self.device)[None]       # (B, L)
        tgt_idx = t[:, None] + torch.arange(1, self.Hz + 1, device=self.device)[None]       # (B, Hz)
        x_seq = self.x[seq_idx]                                                           # (B, L, 2, H, W)
        x_per = torch.cat([self.x[tgt_idx - DAY, 0], self.x[tgt_idx - WEEK, 0]], dim=1)    # (B, 2Hz, H, W)
        x_ext = self.cal[tgt_idx].flatten(1)                                              # (B, Hz*F)
        y = self.y[tgt_idx]                                                               # (B, Hz, H, W)
        return x_seq, x_per, x_ext, y
