"""Optional PyTorch models: 1D-CNN, GRU and a gap-aware GRU (mask + time-since-last).

Requires `pip install torch`. NOTE: written to the same interface as TabModel but
not executed in the authoring sandbox (torch was unavailable) -- smoke-test it
with `python -m rulnet.experiment --synthetic --models cnn1d --seeds 1 --quick`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .config import DCAP, R_MAX
from .windows import Windows


class _CNN(nn.Module):
    def __init__(self, F, w):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(F, 32, 5, padding=2), nn.ReLU(),
                                  nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
                                  nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                       # x: (N, w, F)
        return self.head(self.conv(x.transpose(1, 2))).squeeze(-1)


class _GRU(nn.Module):
    def __init__(self, in_dim, w):
        super().__init__()
        self.rnn = nn.GRU(in_dim, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


class TorchModel:
    def __init__(self, arch: str, F: int, w: int, epochs: int = 25, lr: float = 2e-3,
                 batch: int = 256, seed: int = 0):
        torch.manual_seed(seed)
        self.arch, self.epochs, self.lr, self.batch = arch, epochs, lr, batch
        self.net = _CNN(F, w) if arch == "cnn1d" else _GRU(F + (2 if arch == "gap_gru" else 0), w)

    def _x(self, W: Windows) -> torch.Tensor:
        x = W.values
        if self.arch == "gap_gru":              # values, mask, time-since-last-observation
            x = np.concatenate([x, W.mask[..., None], (W.delta / DCAP)[..., None]], axis=2)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))

    def fit(self, W: Windows, y: np.ndarray):
        x, t = self._x(W), torch.from_numpy(y / R_MAX).float()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(x))
            for i in range(0, len(x), self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                nn.functional.mse_loss(self.net(x[b]), t[b]).backward()
                opt.step()
            sched.step()
        return self

    @torch.no_grad()
    def predict(self, W: Windows) -> np.ndarray:
        self.net.eval()
        x = self._x(W)
        out = torch.cat([self.net(x[i:i + 2048]) for i in range(0, len(x), 2048)])
        return np.clip(out.numpy() * R_MAX, 0, R_MAX)
