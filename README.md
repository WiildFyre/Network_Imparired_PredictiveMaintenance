# rul_telemetry: code for "Network-Impaired Predictive Maintenance"

Implements Sections III-IV of the draft: seeded network impairments, RUL models,
four alert policies (incl. the staleness-aware one), lifecycle alert metrics, and
the experiment/report pipeline.

## Quick start
```bash
pip install -r requirements.txt
python tests/test_core.py                                         # 11 unit tests
python -m rulnet.experiment --synthetic --quick --seeds 2         # ~1 min smoke test
python -m rulnet.experiment --data-dir CMAPSSData \
       --subsets FD001,FD002,FD003,FD004 --seeds 5 --out results  # real study
python -m rulnet.report --results results                         # summary.txt + figures
```
`CMAPSSData/` must contain `train_FD00X.txt`, `test_FD00X.txt`, `RUL_FD00X.txt` (NASA PCoE).
Torch models: add e.g. `--models rf,gru+aug,gap_gru+aug`.

## Layout (maps to the paper)
| File | Paper section |
|---|---|
| `rulnet/impair.py`, `config.py` | IV-C: iid loss, Gilbert-Elliott bursts (mean loss matched), log-normal delay/jitter, QoS 0/1 retransmission, outages |
| `rulnet/windows.py` | III-A: arrival schedule -> window ending at tau_t, age a_t (Eq. 1), LOCF fill, mask + time-since-last |
| `rulnet/models.py`, `torch_models.py` | IV-B: RF, HistGB (XGBoost stand-in), RF with gap features, 1D-CNN, GRU, gap-aware GRU; `+aug` = trained with simulated gaps |
| `rulnet/policies.py` | III-C: threshold, persistence, age-adjusted, staleness-aware; grid tuning on validation engines with sensitivity table |
| `rulnet/metrics.py` | III-B / IV-D: RMSE, NASA score, lead time, missed failures, false alarms, P/R/F1, cost |
| `rulnet/experiment.py`, `report.py` | IV: virtual-clock study, CSV outputs, figures |
| `rulnet/mqtt_replay.py` | IV-C: live Mosquitto validation of the virtual clock |

## Design decisions to confirm (the draft left these open)
1. **What a prediction means.** The model estimates RUL *at the data time* tau_t (newest arrived
   observation); the current RUL is R_tau - a_t. This is what makes the age-adjusted and staleness
   rules meaningful. Accuracy is reported both vs current RUL (`rmse_cur`, includes staleness cost)
   and vs RUL at tau (`rmse_tau`, pure estimation error).
2. **Decision timing.** Decisions happen at the end of cycle t; a message with arrival cycle <= t is
   usable, so delays under one cycle are free.
3. **Missed failure** = no *justified* alert (R <= H + margin) giving >= `L_min` (5) cycles notice.
   **Lead time** is measured from the first justified alert. **False alarm** = alert *episode* whose onset
   has R > H + margin. `Stale-Inspect` counts as an alert (switch via `AlertEval.stale_counts_as_alert`);
   its rate is reported as `stale_frac`.
4. **Lifecycle evaluation** uses held-out *training* engines (60/20/20 train/val/lifecycle split by engine).
   Truncating official test engines at several points is not implemented.
5. **sigma(a) = sigma0 * a** (no model uncertainty); `A_max`, `k`, `delta` are tuned on validation engines
   under a fixed impairment mix, minimizing C_miss*misses + C_false*false alarms (10:1).
6. The persistence policy counts *distinct* predictions, so a frozen prediction counts once.

## Caveats
- **No real C-MAPSS data was available when this was written.** The runs I did used `--synthetic`, a
  C-MAPSS-like generator. Its numbers say nothing about the real benchmark; use them only to check the pipeline.
  With real data, the runner prints official-test last-cycle RMSE and score per model so you can compare with
  published values (Sec. IV-B sanity check).
- `torch_models.py` and `mqtt_replay.run_live` were **not executed** (no torch / broker in the sandbox). The pure
  helpers around them are tested; the rest needs a smoke test on your machine.
- The impairment layer is verified statistically (iid/GE loss rates, burst lengths, QoS 1, reproducibility).
- Not implemented: Transformer, the optional "agreement between live and virtual clock" statistic beyond the
  per-message match rate printed by `mqtt_replay`, and a dashboard.
