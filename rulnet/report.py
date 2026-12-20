"""Summaries and figures from results/prediction.csv and alerts.csv.

    python -m rulnet.report --results results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    r = Path(ap.parse_args(argv).results)
    pred, al = pd.read_csv(r / "prediction.csv"), pd.read_csv(r / "alerts.csv")
    lines = []

    # RQ1: accuracy vs impairment (mean over seeds, 95% CI over seeds)
    g = pred.groupby(["subset", "model", "impairment"])["rmse_cur"].agg(["mean", ci95]).round(2)
    lines += ["RQ1  RMSE vs current RUL (mean, 95% CI over seeds)", g.to_string(), ""]

    # RQ2: does the most accurate model also alert best? (threshold policy, clean + a degraded case)
    acc = pred[pred.impairment == "clean"].groupby(["subset", "model"])["rmse_cur"].mean()
    thr = al[al.policy == "threshold"].groupby(["subset", "model", "impairment"])[["cost", "missed_rate", "fa_per_engine", "f1"]].mean()
    lines += ["RQ2  clean RMSE per model", acc.round(2).to_string(), "",
              "RQ2  alert quality of the plain threshold policy", thr.round(2).to_string(), ""]

    # RQ3: policies compared
    pol = al.groupby(["subset", "impairment", "policy"])[["missed_rate", "fa_per_engine", "lead_mean", "f1", "stale_frac", "cost"]].mean().round(3)
    lines += ["RQ3  policies (mean over models and seeds)", pol.to_string(), ""]
    (r / "summary.txt").write_text("\n".join(lines))

    # Figure 1: RMSE vs nominal loss, iid vs bursty, per subset
    for subset, d in pred.groupby("subset"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
        for ax, fam in zip(axes, ("iid", "ge")):
            for model, m in d.groupby("model"):
                sel = m[(m.family == fam) | (m.impairment == "clean")]
                s = sel.groupby("nominal_loss")["rmse_cur"].agg(["mean", ci95])
                ax.errorbar(s.index * 100, s["mean"], yerr=s["ci95"], marker="o", capsize=2, label=model)
            ax.set(title={"iid": "independent loss", "ge": "bursty loss (Gilbert-Elliott)"}[fam],
                   xlabel="mean packet loss (%)")
        axes[0].set_ylabel("RMSE vs current RUL (cycles)"); axes[0].legend(fontsize=7)
        fig.suptitle(subset); fig.tight_layout(); fig.savefig(r / f"fig_rmse_vs_loss_{subset}.png", dpi=150); plt.close(fig)

    # Figure 2: missed-failure rate and total cost by policy under each impairment
    for subset, d in al.groupby("subset"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, metric in zip(axes, ("missed_rate", "cost")):
            t = d.groupby(["impairment", "policy"])[metric].mean().unstack("policy")
            t.plot.bar(ax=ax, width=0.8); ax.set_title(metric); ax.set_xlabel("")
            ax.tick_params(axis="x", labelrotation=60, labelsize=7)
        axes[1].legend(fontsize=6, loc="upper left"); axes[0].get_legend().remove()
        fig.suptitle(subset); fig.tight_layout(); fig.savefig(r / f"fig_policies_{subset}.png", dpi=150); plt.close(fig)
    print(f"wrote summary.txt and figures to {r}/")


if __name__ == "__main__":
    main()
