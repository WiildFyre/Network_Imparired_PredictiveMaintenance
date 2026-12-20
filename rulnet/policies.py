"""The four alert policies of Sec. III-C and parameter tuning for the proposed one.

Every policy maps per-cycle arrays (R_hat, age, tau) -> state array using only
information available at that cycle. R_hat is the estimate of RUL *at the data
time tau*; `age` is a_t = t - tau_t (Eq. 1).
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from .config import ALERT, NORMAL, STALE, WATCH, AlertEval, PolicyParams


def threshold(rhat, age, tau, p: PolicyParams) -> np.ndarray:
    return np.where(rhat <= p.H, ALERT, NORMAL).astype(np.int8)


def persistence(rhat, age, tau, p: PolicyParams) -> np.ndarray:
    """Alert after k consecutive *distinct* predictions <= H (a frozen prediction counts once)."""
    out = np.zeros(len(rhat), dtype=np.int8)
    run, prev_tau = 0, None
    for t in range(len(rhat)):
        if tau[t] != prev_tau:                        # a new prediction was produced
            run = run + 1 if (tau[t] >= 0 and rhat[t] <= p.H) else 0
            prev_tau = tau[t]
        out[t] = ALERT if run >= p.persist_k else NORMAL
    return out


def age_adjusted(rhat, age, tau, p: PolicyParams) -> np.ndarray:
    return np.where(rhat - age <= p.H, ALERT, NORMAL).astype(np.int8)


def _staleness(rhat, age, p: PolicyParams, gated: bool) -> np.ndarray:
    r_tilde = rhat - age - p.k_sigma * p.sigma0 * age
    state = np.where(r_tilde <= p.H, ALERT, np.where(r_tilde <= p.H + p.delta, WATCH, NORMAL))
    stale = age > p.A_max
    if gated:   # only distrust silence if the last known state was already near-critical
        stale = stale & (rhat - age <= p.H + 2 * p.delta)
    return np.where(stale, STALE, state).astype(np.int8)


def staleness_aware(rhat, age, tau, p: PolicyParams) -> np.ndarray:
    """Normal / Watch / Alert / Stale-Inspect. Stale-Inspect after ANY silence longer than A_max."""
    return _staleness(rhat, age, p, gated=False)


def staleness_gated(rhat, age, tau, p: PolicyParams) -> np.ndarray:
    """As staleness_aware, but Stale-Inspect only when silence follows a near-critical estimate."""
    return _staleness(rhat, age, p, gated=True)


POLICIES = {"threshold": threshold, "persistence": persistence,
            "age_adjusted": age_adjusted, "staleness_aware": staleness_aware,
            "staleness_gated": staleness_gated}
TUNED_POLICIES = ("staleness_aware", "staleness_gated")


def tune_staleness(records: list[dict], ev: AlertEval, base: PolicyParams, policy_fn=None,
                   A_max=(2, 3, 5, 8, 12, 20), k_sigma=(0.0, 0.25, 0.5, 1.0),
                   delta=(5.0, 10.0, 20.0)) -> tuple[PolicyParams, list[dict]]:
    """Grid-search (A_max, k, delta) on validation records minimizing mean alert cost.

    records: dicts with keys rhat, age, tau, rul (one per validation engine/impairment).
    Returns the best PolicyParams and the full sensitivity table (Sec. III-C).
    """
    from .metrics import alert_cost
    policy_fn = policy_fn or staleness_aware
    table = []
    for a, k, d in itertools.product(A_max, k_sigma, delta):
        p = replace(base, A_max=a, k_sigma=k, delta=d)
        cost = alert_cost([policy_fn(r["rhat"], r["age"], r["tau"], p) for r in records],
                          [r["rul"] for r in records], ev)
        table.append({"A_max": a, "k_sigma": k, "delta": d, "val_cost": cost})
    best = min(table, key=lambda r: (r["val_cost"], r["A_max"]))
    return replace(base, A_max=best["A_max"], k_sigma=best["k_sigma"], delta=best["delta"]), table
