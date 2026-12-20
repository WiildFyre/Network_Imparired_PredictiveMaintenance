"""Turn an engine's trajectory plus an arrival schedule into model inputs.

At decision cycle t the monitor holds every observation with arrival <= t. Its
prediction is computed from the window of w cycle-slots ending at tau_t, the
newest observation index that has arrived, so R_hat estimates the RUL *at tau_t*
and the true current RUL is R_{tau_t} - age_t (Eq. 1).

Missing slots are filled by last-observation-carried-forward (the newest arrived
observation at or before the slot); slots before any arrival are back-filled with
the earliest arrived observation (zeros if nothing arrived yet). The mask and
time-since-last-observation channels are returned too, for gap-aware models.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DCAP


@dataclass
class Windows:
    values: np.ndarray    # (N, w, F) filled sensor values
    mask: np.ndarray      # (N, w)    1 if that slot's own observation arrived
    delta: np.ndarray     # (N, w)    cycles since the last real observation, capped
    age: np.ndarray       # (N,)      a_t = t - tau_t
    tau: np.ndarray       # (N,)      index of newest arrived observation (-1: none)
    has_data: np.ndarray  # (N,)      bool

    def __len__(self) -> int:
        return len(self.age)

    def take(self, idx) -> "Windows":
        return Windows(*(getattr(self, f)[idx] for f in
                         ("values", "mask", "delta", "age", "tau", "has_data")))

    @staticmethod
    def concat(parts: list["Windows"]) -> "Windows":
        return Windows(*(np.concatenate([getattr(p, f) for p in parts]) for f in
                         ("values", "mask", "delta", "age", "tau", "has_data")))


def build_windows(X: np.ndarray, arrival: np.ndarray, w: int) -> Windows:
    """One window per decision cycle t = 0..T-1 for a single engine."""
    T, _ = X.shape
    t = np.arange(T)
    arrived = arrival[None, :] <= t[:, None]                       # (T_t, T_j)
    idx = np.where(arrived, np.arange(T, dtype=np.int32)[None, :], -1)
    cm = np.maximum.accumulate(idx, axis=1)                        # newest arrived index <= j
    tau = cm[:, -1]
    has = tau >= 0
    first = np.where(arrived.any(1), arrived.argmax(1), -1)        # earliest arrived index
    slots = tau[:, None] - w + 1 + np.arange(w)[None, :]           # (T, w)
    valid = slots >= 0
    last = np.where(valid, cm[t[:, None], np.clip(slots, 0, T - 1)], -1)
    mask = (valid & (last == slots)).astype(np.float32)
    fill = np.where(last >= 0, last, first[:, None])
    values = np.where((fill >= 0)[..., None], X[np.clip(fill, 0, T - 1)], 0.0).astype(np.float32)
    delta = np.where(last >= 0, np.minimum(slots - last, DCAP), DCAP).astype(np.float32)
    age = np.where(has, t - tau, t + 1)
    return Windows(values, mask, delta, age.astype(np.int64), tau.astype(np.int64), has)


def window_targets(rul: np.ndarray, W: Windows, r_max: int) -> np.ndarray:
    """Capped true RUL at the data time tau (what the model is asked to estimate)."""
    return np.minimum(rul[np.clip(W.tau, 0, None)], r_max).astype(np.float32)
