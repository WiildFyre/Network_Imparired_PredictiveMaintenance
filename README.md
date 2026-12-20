[README (1).md](https://github.com/user-attachments/files/36606853/README.1.md)
# rul_telemetry

Code for the paper *Network-Impaired Predictive Maintenance*. It tests how packet loss, delay and
outages affect Remaining Useful Life (RUL) predictions on NASA C-MAPSS, and how well different
**alert rules** cope with stale data.

**Pipeline:** C-MAPSS engine data → simulated network (loss, bursts, delay, retries, outages) →
what the monitor has actually received → RUL models → alert policies → metrics, tables, figures.

**Status:** run on the real C-MAPSS data (FD001–FD004). Not yet run: the neural models
(`torch_models.py`) and the live MQTT check (`mqtt_replay.py`). See [Known limitations](#known-limitations).

## Quick start

Requires Python 3.9+.

```bash
pip install -r requirements.txt
python tests/test_core.py                                    # expect: 12 tests passed
python -m rulnet.experiment --synthetic --quick --seeds 2    # ~1 min demo on synthetic data
```

Real study (put `train_FD00X.txt`, `test_FD00X.txt`, `RUL_FD00X.txt` for each subset in `CMAPSSData/`).
The `--seed` value changes which engines are held out, so run several splits and pool them:

```bash
python -m rulnet.experiment --data-dir CMAPSSData --subsets FD001,FD002,FD003,FD004 --seeds 5 --seed 0 --out run_s0
python -m rulnet.experiment --data-dir CMAPSSData --subsets FD001,FD002,FD003,FD004 --seeds 5 --seed 1 --out run_s1
python -m rulnet.experiment --data-dir CMAPSSData --subsets FD001,FD002,FD003,FD004 --seeds 5 --seed 2 --out run_s2
python pool_results.py pooled run_s0 run_s1 run_s2
python -m rulnet.report --results pooled
python check_tuning.py run_s0        # how the stale-state policy was tuned, and how often it fired
```

Each run prints last-cycle RMSE and benchmark score on the official test engines before any
impairment is applied. Compare these with published values as a sanity check.

## Command-line options (`rulnet.experiment`)

| Option | Default | Meaning |
|---|---|---|
| `--data-dir` / `--synthetic` | one required | Real NASA files, or the synthetic C-MAPSS-like generator (pipeline testing only) |
| `--subsets` | `FD001` | Comma-separated subsets |
| `--models` | `rf,hgb,rf+aug,rf_gap+aug` | See [Models](#models) |
| `--seeds` | 3 | Network-failure repetitions per condition |
| `--seed` | 0 | Data split / model seed (which engines are held out) |
| `--train-augment` | 2 | Impaired training copies used by `+aug` models |
| `--H` | 30 | Critical threshold in cycles |
| `--w` | 30 | Window length in cycles |
| `--quick` | off | Small impairment grid (5 conditions) |
| `--out` | `results` | Output folder |
| `--n-engines` | 100 | Engines per subset (synthetic only) |

## What is in the box

| File | Purpose |
|---|---|
| `rulnet/config.py` | All defaults: `Impairment`, `PolicyParams`, `AlertEval`, the impairment grid (`default_grid`) |
| `rulnet/impair.py` | Seeded channel: independent loss, Gilbert-Elliott bursts, log-normal delay, QoS 1 retries, outages |
| `rulnet/windows.py` | Builds the model input from what has arrived: window ending at the newest reading, gap filling, age |
| `rulnet/data.py` | C-MAPSS loader, synthetic generator, preprocessing (per-condition normalization for FD002/FD004) |
| `rulnet/models.py` | Random forest, gradient boosting, random forest with gap features |
| `rulnet/torch_models.py` | Optional 1D-CNN, GRU, gap-aware GRU (needs `torch`; untested) |
| `rulnet/policies.py` | Alert policies and tuning of the stale-state parameters |
| `rulnet/metrics.py` | RMSE, benchmark score, lifecycle alert metrics |
| `rulnet/experiment.py` | Runs the whole study and writes the CSVs |
| `rulnet/report.py` | Builds `summary.txt` and figures from the CSVs |
| `rulnet/mqtt_replay.py` | Optional live check through a real MQTT broker (untested against a broker) |
| `check_tuning.py` | Shows tuning results and how often Stale-Inspect fired |
| `pool_results.py` | Combines runs from several data splits |
| `tests/test_core.py` | 12 checks: channel statistics, windows, policies, metrics, MQTT schedule |

## Key ideas

- **A prediction describes the newest reading received.** If the newest reading is `age` cycles old, the
  current RUL is about `prediction − age`. The age-based policies rely on this.
- **Same failures for everyone.** For a given seed, engine and condition, all models and policies face the
  identical simulated network failures.
- **Virtual clock.** Impairments are applied to arrival times directly, which is fast and repeatable. A
  message with arrival cycle ≤ t is usable at the end of cycle t, so delays under one cycle cost nothing.

### Models
`rf` (random forest), `hgb` (gradient boosting), `rf_gap` (random forest plus missingness features),
`cnn1d`, `gru`, `gap_gru` (need torch). Add `+aug` to train on clean data plus windows from simulated
impairments, e.g. `rf_gap+aug`.

### Alert policies
| Name in outputs | Rule |
|---|---|
| `threshold` | Alert when predicted RUL ≤ H |
| `persistence` | Alert after 3 consecutive *new* predictions ≤ H |
| `age_adjusted` | Alert when predicted RUL − age ≤ H |
| `staleness_aware` | Stale-Inspect if age > `A_max`; otherwise Normal / Watch / Alert on the age-penalized estimate |
| `staleness_gated` | Same, but Stale-Inspect only if the last estimate was already near-critical (estimate − age ≤ H + 2δ) |

The two stale-state variants are tuned per model on validation engines (grid over `A_max`, `k_sigma`, `delta`).

### Alert metric definitions (set in `AlertEval`, `config.py`)
- **Justified alert:** an alert raised while true RUL ≤ H + `margin` (10).
- **Missed failure:** no justified alert giving at least `L_min` (5) cycles of notice.
- **Lead time:** failure cycle minus the first justified alert.
- **False alarm:** an alert *episode* starting while true RUL > H + margin.
- **Cost:** `c_miss` (10) × misses + `c_false` (1) × false-alarm episodes, per engine.
- **Stale-Inspect counts as an alert** (`stale_counts_as_alert = True`).

## Outputs

| File | Contents |
|---|---|
| `prediction.csv` | Per subset, model, condition, seed: `rmse_cur` (vs current RUL), `rmse_tau` (vs RUL at the data time), `rmse_late`, `score_late`, `mean_age`, `max_age` |
| `alerts.csv` | Same rows plus `policy`: `missed_rate`, `lead_mean`, `fa_per_engine`, `precision`, `recall`, `f1`, `cost`, `stale_frac` |
| `tuned_params.json` | Chosen stale-state parameters and the full tuning table |
| `summary.txt`, `fig_*.png` | Report tables and figures (from `rulnet.report`) |

## Where to change things

| To change | Edit |
|---|---|
| Critical threshold, window | `--H`, `--w` |
| Margin, minimum notice, cost ratio, whether Stale-Inspect is an alert | `AlertEval` in `rulnet/config.py` |
| RUL cap (125) | `R_MAX` in `rulnet/config.py` |
| Impairment levels, burst length, delay, QoS, outages | `default_grid()` in `rulnet/config.py` |
| Tuning ranges for the stale state | `tune_staleness()` in `rulnet/policies.py` |
| Models and their settings | `rulnet/models.py` |

After changing definitions, rerun everything (the tuning reruns automatically).

## Known limitations

- Only tree-based models have been run. `torch_models.py` has never been executed.
- The channel is simulated. `mqtt_replay.py` has not been run against a broker, so agreement with a live
  MQTT pipeline is unverified; describe the channel as "MQTT-style".
- Alert metrics in `summary.txt` are averages. Confidence intervals must be computed from `alerts.csv`.
- Stale-state parameters are tuned on validation engines under the same kinds of impairment used for testing.
- Official test engines are used only for the clean-data accuracy check; lifecycle alert metrics use held-out
  training engines (60/20/20 split by engine).
- Results depend on the alert definitions and the 10:1 cost ratio. A sensitivity run
  (for example `c_miss = 50`) has not been done.
