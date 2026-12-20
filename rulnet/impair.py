"""Seeded network impairment simulation (virtual clock, Sec. IV-C).

Each engine cycle s produces one message. `simulate_arrivals` returns, for every
message, the cycle at which it reaches the monitor (LOST if never). Messages are
generated at the start of cycle s; the monitor takes its decision at the *end* of
cycle t, so a message with arrival cycle <= t is usable at t. Delays shorter than
one cycle therefore do not hurt; reordering emerges when arrival cycles are not
monotone in s.
"""
from __future__ import annotations

import zlib

import numpy as np

from .config import LOST, Impairment


def engine_rng(seed: int, uid: int, name: str) -> np.random.Generator:
    """Deterministic per-(seed, engine, impairment) stream, independent of models."""
    return np.random.default_rng([int(seed), int(uid), zlib.crc32(name.encode())])


def _loss_prob_series(cfg: Impairment, horizon: int, rng: np.random.Generator) -> np.ndarray:
    if cfg.loss_model == "iid":
        return np.full(horizon, cfg.p)
    if cfg.loss_model != "ge":
        raise ValueError(f"unknown loss_model {cfg.loss_model!r}")
    p_gb, p_bg = cfg.ge_transitions()
    pi_b = p_gb / (p_gb + p_bg) if (p_gb + p_bg) > 0 else 0.0
    u = rng.random(horizon)
    bad = np.empty(horizon, dtype=bool)
    state = rng.random() < pi_b
    for i in range(horizon):
        bad[i] = state
        state = (u[i] >= p_bg) if state else (u[i] < p_gb)
    return np.where(bad, cfg.loss_bad, cfg.loss_good)


def _outages(cfg: Impairment, horizon: int, rng: np.random.Generator) -> np.ndarray:
    down = np.zeros(horizon, dtype=bool)
    if cfg.outage_rate > 0:
        starts = np.flatnonzero(rng.random(horizon) < cfg.outage_rate)
        for i in starts:
            down[i:i + rng.geometric(1.0 / cfg.outage_len)] = True
    return down


def _delays(cfg: Impairment, n: int, rng: np.random.Generator) -> np.ndarray:
    if cfg.delay_median <= 0:
        return np.zeros(n, dtype=np.int64)
    d = rng.lognormal(np.log(cfg.delay_median), cfg.delay_sigma, n)
    return np.floor(d).astype(np.int64)


def simulate_arrivals(T: int, cfg: Impairment, rng: np.random.Generator) -> np.ndarray:
    """Arrival cycle for each of the T messages of one engine (LOST if dropped).

    QoS 1: a message whose transmission is lost is retransmitted `rto` cycles
    later (up to `max_retries`), each attempt seeing the channel state at its own
    send time -- so retries inside a burst or outage fail too.
    """
    n_att = 1 if cfg.qos == 0 else 1 + cfg.max_retries
    horizon = T + (n_att - 1) * cfg.rto + 1
    p_loss = _loss_prob_series(cfg, horizon, rng)
    down = _outages(cfg, horizon, rng)
    s = np.arange(T)
    arrival = np.full(T, LOST, dtype=np.int64)
    pending = np.ones(T, dtype=bool)
    for k in range(n_att):
        send = s + k * cfg.rto
        lost = (rng.random(T) < p_loss[send]) | down[send]
        d = _delays(cfg, T, rng)
        ok = pending & ~lost
        arrival[ok] = send[ok] + d[ok]
        pending &= lost
    return arrival


def clean_arrivals(T: int) -> np.ndarray:
    return np.arange(T, dtype=np.int64)
