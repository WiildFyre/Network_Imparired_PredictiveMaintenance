"""C-MAPSS loading, a synthetic stand-in generator, and preprocessing (Sec. IV-A)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# (operating conditions, fault modes) of the four official subsets
SUBSET_SPECS = {"FD001": (1, 1), "FD002": (6, 1), "FD003": (1, 2), "FD004": (6, 2)}


@dataclass
class Engine:
    uid: int
    settings: np.ndarray   # (T, 3)
    sensors: np.ndarray    # (T, 21)
    rul: np.ndarray        # (T,) true uncapped RUL, last cycle = 0

    @property
    def T(self) -> int:
        return len(self.rul)


def load_cmapss(data_dir: str | Path, subset: str):
    """Read train_/test_/RUL_ files of one subset. Returns (train, test).

    Test engines are truncated before failure; their RUL at cycle t is
    RUL_final + (T - 1 - t), so `test[i].rul[-1]` is the official label.
    """
    d = Path(data_dir)
    cols = ["unit", "cycle"] + [f"set{i}" for i in (1, 2, 3)] + [f"s{i}" for i in range(1, 22)]

    def read(fname):
        import pandas as pd
        return pd.read_csv(d / fname, sep=r"\s+", header=None, names=cols, engine="python")

    def to_engines(df, final_rul=None):
        out = []
        for unit, g in df.groupby("unit"):
            T = len(g)
            end = 0 if final_rul is None else int(final_rul[int(unit) - 1])
            out.append(Engine(int(unit), g[["set1", "set2", "set3"]].to_numpy(np.float64),
                              g[[f"s{i}" for i in range(1, 22)]].to_numpy(np.float64),
                              (end + np.arange(T - 1, -1, -1)).astype(np.int64)))
        return out

    train = to_engines(read(f"train_{subset}.txt"))
    final = np.loadtxt(d / f"RUL_{subset}.txt").astype(int)
    test = to_engines(read(f"test_{subset}.txt"), final)
    for e in test:           # keep uids disjoint from training engines
        e.uid += 100_000
    return train, test


def make_synthetic(n_engines: int, n_conditions: int, n_faults: int, seed: int,
                   uid0: int = 1) -> list[Engine]:
    """C-MAPSS-like run-to-failure data (NOT the real benchmark).

    Convex health decay, 14 informative + 7 constant sensors, engine-to-engine
    variation in initial wear and degradation rate, optional operating
    conditions (large sensor offsets that must be normalized away) and fault
    modes (different informative-sensor signatures).
    """
    g = np.random.default_rng(seed)
    ns = 21
    base = g.uniform(20, 1500, ns)
    noise = base * g.uniform(0.002, 0.01, ns)
    informative = np.zeros(ns, bool)
    informative[g.choice(ns, 14, replace=False)] = True
    noise = np.where(informative, noise, 0.0)
    drift = np.zeros((n_faults, ns))
    for f in range(n_faults):
        sub = informative if f == 0 else informative & (g.random(ns) < 0.8)
        drift[f] = sub * g.choice([-1, 1], ns) * g.uniform(4, 15, ns) * noise
    cond_centers = np.stack([g.uniform(0, 42000, 6), g.uniform(0, 0.84, 6), g.choice([60, 100], 6)], 1)
    cond_off = g.normal(0, 30, (6, ns)) * np.where(informative, noise, base * 0.005)
    engines = []
    for i in range(n_engines):
        ge = np.random.default_rng([seed, i])
        T = int(ge.integers(130, 361))
        u = np.arange(T) / (T - 1)
        b = ge.uniform(1.0, 4.0)
        h = (np.exp(b * u) - 1) / (np.exp(b) - 1)
        mult = np.clip(1 + 0.15 * ge.standard_normal(), 0.6, 1.5)
        x0 = ge.standard_normal(ns) * noise
        f = int(ge.integers(n_faults))
        c = ge.integers(n_conditions, size=T) if n_conditions > 1 else np.zeros(T, int)
        sensors = (base + cond_off[c] * (n_conditions > 1) + x0 + mult * drift[f][None, :] * h[:, None]
                   + ge.standard_normal((T, ns)) * noise)
        settings = cond_centers[c] if n_conditions > 1 else np.tile(cond_centers[0], (T, 1))
        settings = settings + ge.standard_normal((T, 3)) * np.array([1e-3, 1e-5, 1e-3])
        engines.append(Engine(uid0 + i, settings, sensors, np.arange(T - 1, -1, -1)))
    return engines


class Preprocessor:
    """Drop constant sensors; z-score globally or per operating condition."""

    def __init__(self, n_conditions: int = 1, seed: int = 0):
        self.n_conditions, self.seed = n_conditions, seed

    def _cond(self, settings: np.ndarray) -> np.ndarray:
        if self.n_conditions == 1:
            return np.zeros(len(settings), int)
        return self.km.predict((settings - self.s_mu) / self.s_sd)

    def fit(self, engines: list[Engine]) -> "Preprocessor":
        S = np.concatenate([e.sensors for e in engines])
        if self.n_conditions > 1:
            from sklearn.cluster import KMeans
            st = np.concatenate([e.settings for e in engines])
            self.s_mu, self.s_sd = st.mean(0), st.std(0) + 1e-12
            self.km = KMeans(self.n_conditions, n_init=5, random_state=self.seed).fit(
                (st - self.s_mu) / self.s_sd)
        c = self._cond(np.concatenate([e.settings for e in engines]))
        self.mu = np.stack([S[c == k].mean(0) if (c == k).any() else S.mean(0)
                            for k in range(self.n_conditions)])
        self.sd = np.stack([S[c == k].std(0) if (c == k).any() else S.std(0)
                            for k in range(self.n_conditions)])
        self.keep = (self.sd > 1e-6).all(0)
        self.sd = np.where(self.sd > 1e-6, self.sd, 1.0)
        return self

    def transform(self, e: Engine) -> np.ndarray:
        c = self._cond(e.settings)
        return ((e.sensors - self.mu[c]) / self.sd[c])[:, self.keep].astype(np.float32)
