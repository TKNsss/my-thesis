"""LSTM without convolutions (ablation): same inputs as CNN-LSTM, but every frame
is flattened into a vector, so the model gets no notion of spatial neighbourhood.
Comparing it with CNN-LSTM measures what the CNN contributes.
"""
from __future__ import annotations

import torch
from torch import nn


class LSTMOnly(nn.Module):
    def __init__(self, rows: int, cols: int, horizon: int, n_ext: int, in_ch: int = 2,
                 lstm_hidden: int = 128, lstm_layers: int = 2, dropout: float = 0.2, **_):
        super().__init__()
        self.rows, self.cols, self.horizon = rows, cols, horizon
        n = rows * cols
        self.inp = nn.Sequential(nn.Linear(in_ch * n, 256), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(256, lstm_hidden, num_layers=lstm_layers, batch_first=True,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        self.periodic = nn.Sequential(nn.Linear(2 * horizon * n, 128), nn.ReLU())
        self.ext = nn.Sequential(nn.Linear(n_ext, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(lstm_hidden + 128 + 64, 256), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(256, horizon * n))
        # per-pixel seasonal skip (same role as the 1x1 conv in CNN-LSTM, no spatial mixing)
        self.skip_w = nn.Parameter(torch.zeros(horizon, 2 * horizon, rows, cols))
        self.skip_b = nn.Parameter(torch.zeros(horizon, rows, cols))
        self.out = nn.Softplus()

    def forward(self, x_seq, x_per, x_ext):
        B, L = x_seq.shape[:2]
        _, (h, _) = self.lstm(self.inp(x_seq.reshape(B, L, -1)))
        fused = torch.cat([h[-1], self.periodic(x_per.flatten(1)), self.ext(x_ext)], dim=1)
        skip = torch.einsum("bkhw,jkhw->bjhw", x_per, self.skip_w) + self.skip_b
        y = self.head(fused).view(B, self.horizon, self.rows, self.cols) + skip
        return self.out(y)
