"""End-to-end study (virtual clock): train -> tune policy -> replay under impairments.

    python -m rulnet.experiment --synthetic --quick                      # smoke test
    python -m rulnet.experiment --data-dir CMAPSSData --subsets FD001,FD002,FD003,FD004
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AlertEval, Impairment, PolicyParams, R_MAX, default_grid, validation_mix
from .data import SUBSET_SPECS, Preprocessor, load_cmapss, make_synthetic
from .impair import clean_arrivals, engine_rng, simulate_arrivals
from .metrics import (aggregate_alerts, aggregate_prediction, alert_engine, nasa_score,
                      prediction_metrics, rmse)
from .models import make_model, parse_spec
from .policies import POLICIES, TUNED_POLICIES, tune_staleness
from .windows import Windows, build_windows, window_targets


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def split_engines(engines, seed, frac=(0.6, 0.2, 0.2)):
    idx = np.random.default_rng(seed).permutation(len(engines))
    a, b = int(frac[0] * len(idx)), int((frac[0] + frac[1]) * len(idx))
    pick = lambda ids: [engines[i] for i in ids]
    return pick(idx[:a]), pick(idx[a:b]), pick(idx[b:])


def training_set(Xs, ruls, uids, w, grid, n_aug, seed):
    """Clean windows (+ n_aug impaired copies, half of the rows each) with targets at tau."""
    parts, ys = [], []
    for X, r in zip(Xs, ruls):
        W = build_windows(X, clean_arrivals(len(X)), w)
        parts.append(W); ys.append(window_targets(r, W, R_MAX))
    clean = (Windows.concat(parts), np.concatenate(ys))
    aug = None
    if n_aug:
        pool = [g for g in grid if g.name != "clean"]
        rng = np.random.default_rng(seed + 7)
        parts, ys = [], []
        for c in range(n_aug):
            for X, r, uid in zip(Xs, ruls, uids):
                cfg = pool[rng.integers(len(pool))]
                W = build_windows(X, simulate_arrivals(len(X), cfg, engine_rng(seed + 500 + c, uid, cfg.name)), w)
                keep = np.flatnonzero(W.has_data & (rng.random(len(W)) < 0.5))
                W = W.take(keep)
                parts.append(W); ys.append(window_targets(r, W, R_MAX))
        aug = (Windows.concat(parts), np.concatenate(ys))
    return clean, aug


def replay(models, Xs, ruls, uids, cfg: Impairment, seed, w):
    """Replay engines through one impairment; return per-model per-engine predictions."""
    arrivals = [simulate_arrivals(len(X), cfg, engine_rng(seed, u, cfg.name)) for X, u in zip(Xs, uids)]
    wins = [build_windows(X, a, w) for X, a in zip(Xs, arrivals)]
    allW = Windows.concat(wins)
    bounds = np.cumsum([0] + [len(x) for x in Xs])
    out = {}
    for name, m in models.items():
        pred = m.predict(allW)
        pred = np.where(allW.has_data, pred, R_MAX)          # nothing received yet -> prior
        out[name] = [dict(rhat=pred[bounds[i]:bounds[i + 1]], age=wins[i].age, tau=wins[i].tau, rul=ruls[i])
                     for i in range(len(Xs))]
    return out


def run_subset(subset, train_pool, official_test, n_cond, args, pred_rows, alert_rows, tuned_out):
    w, ev, base = args.w, AlertEval(H=args.H), PolicyParams(H=args.H)
    grid = default_grid(args.quick)
    tr, va, lf = split_engines(train_pool, args.seed)
    log(f"{subset}: {len(tr)} train / {len(va)} val / {len(lf)} lifecycle engines")
    prep = Preprocessor(n_cond, args.seed).fit(tr)
    tx = lambda es: [prep.transform(e) for e in es]
    Xtr, Xva, Xlf = tx(tr), tx(va), tx(lf)
    F = Xtr[0].shape[1]
    clean, aug = training_set(Xtr, [e.rul for e in tr], [e.uid for e in tr], w, grid, args.train_augment, args.seed)
    log(f"{subset}: {F} sensors kept; {len(clean[1])} clean + {0 if aug is None else len(aug[1])} augmented training windows")

    models = {}
    for spec in args.models:
        _, use_aug = parse_spec(spec)
        if use_aug and aug is None:
            raise SystemExit(f"{spec} needs --train-augment > 0")
        W, y = (Windows.concat([clean[0], aug[0]]), np.concatenate([clean[1], aug[1]])) if use_aug else clean
        t0 = time.time()
        models[spec] = make_model(spec, F, w, args.seed).fit(W, y)
        log(f"{subset}: trained {spec} on {len(y)} windows in {time.time() - t0:.0f}s")

    # Sanity check on clean data (Sec. IV-B)
    if official_test:
        Xte = tx(official_test)
        for spec, m in models.items():
            pr = [m.predict(build_windows(X, clean_arrivals(len(X)), w))[-1] for X in Xte]
            true = np.array([e.rul[-1] for e in official_test])
            log(f"{subset}: official-test last-cycle {spec}: RMSE={rmse(pr, true):.2f} "
                f"score={nasa_score(pr, true).sum():.0f}  (compare with published values)")

    # Tune the staleness-aware policy on validation engines (Sec. III-C)
    vmix, vruls, vuids = validation_mix(grid), [e.rul for e in va], [e.uid for e in va]
    val_recs = {s: [] for s in models}
    for cfg in vmix:
        for s, recs in replay(models, Xva, vruls, vuids, cfg, 10_000 + args.seed, w).items():
            val_recs[s] += recs
    tuned = {}
    for s in models:
        for pname in TUNED_POLICIES:
            tuned[s, pname], table = tune_staleness(val_recs[s], ev, base, POLICIES[pname])
            q = tuned[s, pname]
            log(f"{subset}: {s} {pname} tuned A_max={q.A_max} k={q.k_sigma} delta={q.delta}")
            tuned_out[f"{subset}/{s}/{pname}"] = {"params": asdict(q), "sensitivity": table}

    # Main replay
    lruls, luids = [e.rul for e in lf], [e.uid for e in lf]
    for cfg in grid:
        for seed in range(args.seeds):
            meta = dict(subset=subset, impairment=cfg.name, family=cfg.family,
                        nominal_loss=cfg.nominal_loss() if cfg.family != "delay" else 0.0, seed=seed)
            for s, recs in replay(models, Xlf, lruls, luids, cfg, seed, w).items():
                pred_rows.append({**meta, "model": s, **aggregate_prediction(
                    [prediction_metrics(r["rhat"], r["age"], r["tau"], r["rul"]) for r in recs])})
                for pname, fn in POLICIES.items():
                    p = tuned[s, pname] if pname in TUNED_POLICIES else base
                    rows = [alert_engine(fn(r["rhat"], r["age"], r["tau"], p), r["rul"], ev) for r in recs]
                    alert_rows.append({**meta, "model": s, "policy": pname, **aggregate_alerts(rows, ev)})
        log(f"{subset}: finished impairment {cfg.name}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", help="folder with train_FD00X.txt, test_FD00X.txt, RUL_FD00X.txt")
    ap.add_argument("--synthetic", action="store_true", help="use the synthetic C-MAPSS-like generator")
    ap.add_argument("--n-engines", type=int, default=100, help="synthetic engines per subset")
    ap.add_argument("--subsets", default="FD001")
    ap.add_argument("--models", default="rf,hgb,rf+aug,rf_gap+aug", type=lambda s: s.split(","))
    ap.add_argument("--train-augment", type=int, default=2, help="impaired copies for '+aug' models")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0, help="split / model seed")
    ap.add_argument("--H", type=int, default=30)
    ap.add_argument("--w", type=int, default=30)
    ap.add_argument("--quick", action="store_true", help="small impairment grid")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    if not (args.data_dir or args.synthetic):
        ap.error("give --data-dir or --synthetic")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pred_rows, alert_rows, tuned = [], [], {}
    for subset in args.subsets.split(","):
        n_cond, n_fault = SUBSET_SPECS[subset]
        if args.data_dir:
            pool, test = load_cmapss(args.data_dir, subset)
        else:
            pool, test = make_synthetic(args.n_engines, n_cond, n_fault, seed=int(subset[-1])), None
        run_subset(subset, pool, test, n_cond, args, pred_rows, alert_rows, tuned)
    pd.DataFrame(pred_rows).to_csv(out / "prediction.csv", index=False)
    pd.DataFrame(alert_rows).to_csv(out / "alerts.csv", index=False)
    (out / "tuned_params.json").write_text(json.dumps(tuned, indent=1))
    log(f"wrote {out}/prediction.csv, alerts.csv, tuned_params.json")


if __name__ == "__main__":
    main()
