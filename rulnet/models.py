"""RUL regressors with a common fit/predict interface on `Windows`.

Specs: rf | hgb | rf_gap | cnn1d | gru | gap_gru, each optionally suffixed
"+aug" (trained on clean data plus windows from simulated impairments).
`rf_gap` adds window-level missingness features; the torch models live in
torch_models.py and are imported lazily.
"""
from __future__ import annotations

import numpy as np

from .config import DCAP, R_MAX
from .windows import Windows

TORCH_MODELS = {"cnn1d", "gru", "gap_gru"}


def tab_features(W: Windows, use_gap: bool = False) -> np.ndarray:
    """Per-sensor last / mean / std / slope over the window (+ missingness stats)."""
    v = W.values
    w = v.shape[1]
    k = np.arange(w) - (w - 1) / 2
    slope = np.einsum("nwf,w->nf", v, k) / (k ** 2).sum()
    feats = [v[:, -1, :], v.mean(1), v.std(1), slope]
    if use_gap:
        feats.append(np.stack([1 - W.mask.mean(1), W.delta.mean(1) / DCAP,
                               (W.mask[:, -5:] == 0).mean(1)], 1))
    return np.concatenate(feats, 1).astype(np.float32)


class TabModel:
    def __init__(self, est, use_gap: bool):
        self.est, self.use_gap = est, use_gap

    def fit(self, W: Windows, y: np.ndarray):
        self.est.fit(tab_features(W, self.use_gap), y)
        return self

    def predict(self, W: Windows) -> np.ndarray:
        return np.clip(self.est.predict(tab_features(W, self.use_gap)), 0, R_MAX)


def parse_spec(spec: str) -> tuple[str, bool]:
    base, _, aug = spec.partition("+")
    if aug not in ("", "aug"):
        raise ValueError(f"bad model spec {spec!r}")
    return base, aug == "aug"


def make_model(spec: str, n_features: int, w: int, seed: int = 0):
    base, _ = parse_spec(spec)
    if base in ("rf", "rf_gap"):
        from sklearn.ensemble import RandomForestRegressor
        est = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.33,
                                    max_samples=0.5, n_jobs=-1, random_state=seed)
        return TabModel(est, base == "rf_gap")
    if base == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return TabModel(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                      random_state=seed), False)
    if base in TORCH_MODELS:
        from .torch_models import TorchModel
        return TorchModel(base, n_features, w, seed=seed)
    raise ValueError(f"unknown model {spec!r}")
