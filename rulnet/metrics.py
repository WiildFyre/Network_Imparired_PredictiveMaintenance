"""Prediction metrics (RMSE, NASA score) and lifecycle alert metrics (Sec. III-B)."""
from __future__ import annotations

import numpy as np

from .config import ALERT, STALE, AlertEval, R_MAX


def rmse(pred, true) -> float:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.sqrt(np.mean((pred - true) ** 2))) if len(pred) else float("nan")


def nasa_score(pred, true) -> np.ndarray:
    """Per-sample asymmetric score of Saxena et al.; late predictions (d>0) cost more."""
    d = np.asarray(pred, float) - np.asarray(true, float)
    return np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)


def prediction_metrics(rhat, age, tau, rul, r_max: int = R_MAX, late_below: int = 50) -> dict:
    """Accuracy of one engine's held predictions.

    rmse_cur : vs the capped *current* RUL R_t (includes the penalty of stale data)
    rmse_tau : vs the capped RUL at the data time R_tau (pure estimation error)
    *_late   : only cycles with true R_t <= late_below, where errors cost most
    """
    cur = np.minimum(rul, r_max)
    has = tau >= 0
    at_tau = np.minimum(rul[np.clip(tau, 0, None)], r_max)
    late = rul <= late_below
    return {"se_cur": float(np.sum((rhat - cur) ** 2)), "n": len(rul),
            "se_tau": float(np.sum((rhat[has] - at_tau[has]) ** 2)), "n_tau": int(has.sum()),
            "se_late": float(np.sum((rhat[late] - cur[late]) ** 2)), "n_late": int(late.sum()),
            "score_late": float(nasa_score(rhat[late], cur[late]).sum()),
            "age_sum": float(age.sum()), "age_max": int(age.max())}


def aggregate_prediction(parts: list[dict]) -> dict:
    s = lambda k: sum(p[k] for p in parts)
    return {"rmse_cur": np.sqrt(s("se_cur") / s("n")),
            "rmse_tau": np.sqrt(s("se_tau") / max(s("n_tau"), 1)),
            "rmse_late": np.sqrt(s("se_late") / max(s("n_late"), 1)),
            "score_late": s("score_late") / max(s("n_late"), 1),
            "mean_age": s("age_sum") / s("n"), "max_age": max(p["age_max"] for p in parts)}


def alert_engine(states: np.ndarray, rul: np.ndarray, ev: AlertEval) -> dict:
    """Lifecycle alert outcome for one engine.

    Alert-like cycles: Alert (and Stale-Inspect if ev.stale_counts_as_alert).
    justified alert : alert-like cycle with R_t <= H + margin
    missed failure  : no justified alert giving at least L_min cycles of notice
    lead time       : failure cycle - first justified alert cycle
    false alarm     : alert *episode* (onset) that starts while R_t > H + margin
    """
    T = len(rul)
    alert = (states == ALERT) | ((states == STALE) if ev.stale_counts_as_alert else False)
    crit, just = rul <= ev.H, rul <= ev.H + ev.margin
    onset = alert & ~np.r_[False, alert[:-1]]
    first = np.flatnonzero(alert & just)
    lead = float(T - 1 - first[0]) if len(first) else float("nan")
    return {"missed": bool(len(first) == 0 or lead < ev.L_min), "lead": lead,
            "fa": int(np.sum(onset & ~just)),
            "tp": int(np.sum(alert & crit)), "fp": int(np.sum(alert & ~crit)),
            "fn": int(np.sum(~alert & crit)), "T": T, "stale": int(np.sum(states == STALE))}


def aggregate_alerts(rows: list[dict], ev: AlertEval) -> dict:
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    leads = [r["lead"] for r in rows if not np.isnan(r["lead"])]
    n = len(rows)
    return {"missed_rate": sum(r["missed"] for r in rows) / n,
            "lead_mean": float(np.mean(leads)) if leads else float("nan"),
            "fa_per_engine": sum(r["fa"] for r in rows) / n,
            "precision": prec, "recall": rec, "f1": f1,
            "cost": sum(ev.c_miss * r["missed"] + ev.c_false * r["fa"] for r in rows) / n,
            "stale_frac": sum(r["stale"] for r in rows) / sum(r["T"] for r in rows)}


def alert_cost(states_list: list[np.ndarray], rul_list: list[np.ndarray], ev: AlertEval) -> float:
    return aggregate_alerts([alert_engine(s, r, ev) for s, r in zip(states_list, rul_list)], ev)["cost"]
