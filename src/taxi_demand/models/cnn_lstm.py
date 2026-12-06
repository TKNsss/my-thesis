"""CNN-LSTM for spatio-temporal taxi demand.

        x_seq (B, L, 2, H, W)
              │  shared CNN encoder applied to every time step (TimeDistributed)
              ▼  Conv-BN-ReLU ×2 → MaxPool → Linear  → (B, L, embed)
        LSTM over the L encoded frames → last hidden state (B, lstm_hidden)
              │
   x_per ─ CNN ─┤ concat ─ FC ─ reshape (B, Hz, H, W) ─┐
   x_ext ─ MLP ─┘                                       + pixel-wise 1×1 conv of x_per (seasonal skip)
                                                        ▼ Softplus → expected pickups (non-negative)

Fixes the old model, which applied Conv3D to demand and an LSTM only to the
calendar features, on a 5×5 grid of KMeans zone ids that had no spatial meaning.
"""
from __future__ import annotations

import torch
from torch import nn


class CNNLSTM(nn.Module):
    def __init__(self, rows: int, cols: int, horizon: int, n_ext: int, in_ch: int = 2,
                 conv_channels=(32, 64), embed_dim: int = 256, lstm_hidden: int = 128,
                 lstm_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.rows, self.cols, self.horizon = rows, cols, horizon
        c1, c2 = conv_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(),
            nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        enc_hw = (rows // 2) * (cols // 2)
        self.embed = nn.Sequential(nn.Flatten(), nn.Linear(c2 * enc_hw, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, num_layers=lstm_layers, batch_first=True,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        self.periodic = nn.Sequential(
            nn.Conv2d(2 * horizon, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * enc_hw, 128), nn.ReLU(),
        )
        self.ext = nn.Sequential(nn.Linear(n_ext, 64), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden + 128 + 64, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, horizon * rows * cols),
        )
        self.skip = nn.Conv2d(2 * horizon, horizon, 1)
        self.out = nn.Softplus()

    def forward(self, x_seq, x_per, x_ext):
        B, L = x_seq.shape[:2]
        z = self.embed(self.encoder(x_seq.flatten(0, 1))).view(B, L, -1)    # CNN per time step
        _, (h, _) = self.lstm(z)
        fused = torch.cat([h[-1], self.periodic(x_per), self.ext(x_ext)], dim=1)
        y = self.head(fused).view(B, self.horizon, self.rows, self.cols) + self.skip(x_per)
        return self.out(y)
