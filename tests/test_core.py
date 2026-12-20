"""Run with `python tests/test_core.py` (or pytest, if installed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulnet.config import ALERT, LOST, NORMAL, STALE, WATCH, AlertEval, Impairment, PolicyParams
from rulnet.impair import clean_arrivals, simulate_arrivals
from rulnet.metrics import alert_engine, nasa_score
from rulnet.mqtt_replay import arrivals_from_log, build_schedule
from rulnet.policies import age_adjusted, persistence, staleness_aware, staleness_gated, threshold
from rulnet.windows import build_windows


def run_lengths(lost):
    runs, c = [], 0
    for x in lost:
        if x: c += 1
        elif c: runs.append(c); c = 0
    return np.mean(runs) if runs else 0.0


def test_clean_channel_is_identity():
    a = simulate_arrivals(100, Impairment("clean"), np.random.default_rng(0))
    assert (a == clean_arrivals(100)).all()


def test_iid_and_ge_match_mean_loss_but_ge_is_burstier():
    T = 200_000
    iid = simulate_arrivals(T, Impairment("i", p=0.2), np.random.default_rng(1)) == LOST
    ge = simulate_arrivals(T, Impairment("g", loss_model="ge", p=0.2, mean_burst=5), np.random.default_rng(2)) == LOST
    assert abs(iid.mean() - 0.2) < 0.01 and abs(ge.mean() - 0.2) < 0.01
    assert run_lengths(ge) > 3 * run_lengths(iid)           # ~5 vs ~1.25


def test_qos1_reduces_loss_and_adds_delay():
    T = 100_000
    q0 = simulate_arrivals(T, Impairment("a", p=0.3), np.random.default_rng(3))
    q1 = simulate_arrivals(T, Impairment("b", p=0.3, qos=1, rto=2, max_retries=3), np.random.default_rng(3))
    assert (q1 == LOST).mean() < 0.3 * (q0 == LOST).mean() + 0.01   # ~0.3^4 = 0.008
    got = q1 != LOST
    assert (q1[got] - np.arange(T)[got]).max() >= 2                  # retransmissions arrive late


def test_seeded_reproducibility():
    c = Impairment("x", loss_model="ge", p=0.2, delay_median=2.0, outage_rate=0.01)
    assert (simulate_arrivals(500, c, np.random.default_rng(9)) == simulate_arrivals(500, c, np.random.default_rng(9))).all()


def test_clean_windows_are_plain_sliding_windows():
    X = np.random.default_rng(0).normal(size=(60, 3)).astype(np.float32)
    W = build_windows(X, clean_arrivals(60), 10)
    assert (W.age == 0).all() and W.has_data.all()
    assert np.allclose(W.values[25], X[16:26]) and W.mask[25].all()
    assert W.mask[3].sum() == 4                                       # padded start


def test_gap_filling_age_and_reordering():
    X = np.arange(20, dtype=np.float32)[:, None]
    arr = clean_arrivals(20)
    arr[10:13] = LOST           # observations 10-12 lost
    arr[7] = 9                  # observation 7 delayed by 2 cycles
    W = build_windows(X, arr, 5)
    assert (W.tau[10:13] == 9).all() and W.age[10:13].tolist() == [1, 2, 3]
    assert W.age[13] == 0 and W.tau[13] == 13
    assert W.values[13, :, 0].tolist() == [9, 9, 9, 9, 13]            # LOCF fill
    assert W.mask[13].tolist() == [1, 0, 0, 0, 1]
    assert W.delta[13].tolist() == [0, 1, 2, 3, 0]
    # reordering: obs 7 is late, so at t=8 its slot is LOCF-filled from obs 6; usable from t=9
    assert W.tau[7] == 6 and W.tau[8] == 8 and W.tau[9] == 9
    assert W.values[8, :, 0].tolist() == [4, 5, 6, 6, 8] and W.mask[8].tolist() == [1, 1, 1, 0, 1]
    assert W.values[9, :, 0].tolist() == [5, 6, 7, 8, 9] and W.mask[9].all()


def test_nothing_arrived_yet():
    X = np.ones((10, 2), np.float32)
    arr = np.full(10, LOST); arr[5:] = np.arange(5, 10)
    W = build_windows(X, arr, 4)
    assert (~W.has_data[:5]).all() and W.has_data[5:].all()
    assert (W.age[:5] == np.arange(1, 6)).all() and (W.values[:5] == 0).all()


def test_policies():
    p = PolicyParams(H=30, persist_k=3, A_max=5, k_sigma=0.5, sigma0=1.0, delta=10)
    rhat = np.array([50., 50, 50, 50, 50]); age = np.array([0, 10, 20, 0, 0]); tau = np.array([0, 0, 0, 3, 4])
    assert (threshold(rhat, age, tau, p) == NORMAL).all()
    # age-adjusted: 50 - 20 = 30 <= H
    assert age_adjusted(rhat, age, tau, p)[2] == ALERT and age_adjusted(rhat, age, tau, p)[1] == NORMAL
    s = staleness_aware(rhat, age, tau, p)
    assert s[0] == NORMAL and s[1] == STALE and s[2] == STALE
    # persistence counts distinct predictions, so a frozen prediction does not satisfy k
    r2 = np.array([20., 20, 20, 20, 20, 20]); t2 = np.array([0, 0, 0, 0, 0, 0])
    assert (persistence(r2, np.arange(6), t2, p) == NORMAL).all()
    r3 = np.array([20., 20, 20, 20]); t3 = np.arange(4)
    assert persistence(r3, np.zeros(4), t3, p).tolist() == [0, 0, ALERT, ALERT]
    # Watch band: r_tilde = 50 - 2 - 0.5*2 = 47 > 40 -> Normal; 38 -> Watch
    assert staleness_aware(np.array([41.]), np.array([2]), np.array([0]), p)[0] == WATCH


def test_gated_stale_ignores_silence_when_far_from_critical():
    p = PolicyParams(H=30, A_max=5, delta=10)
    far, near = np.array([120.]), np.array([45.])
    assert staleness_aware(far, np.array([10]), np.array([0]), p)[0] == STALE
    assert staleness_gated(far, np.array([10]), np.array([0]), p)[0] == NORMAL
    assert staleness_gated(near, np.array([10]), np.array([0]), p)[0] == STALE


def test_alert_metrics():
    ev = AlertEval(H=10, margin=5, L_min=3)
    T = 100; rul = np.arange(T - 1, -1, -1)
    early = np.zeros(T, np.int8); early[20:] = ALERT        # onset at R=79 = false alarm; first justified alert at R=15
    r = alert_engine(early, rul, ev)
    assert r["fa"] == 1 and r["lead"] == 15 and not r["missed"]
    justified = np.zeros(T, np.int8); justified[89:] = ALERT  # R=10 at t=89; lead 10, no false alarm
    r = alert_engine(justified, rul, ev)
    assert r["fa"] == 0 and r["lead"] == 10 and r["tp"] == 11 and r["fn"] == 0
    late = np.zeros(T, np.int8); late[98:] = ALERT            # lead 1 < L_min -> missed
    assert alert_engine(late, rul, ev)["missed"]
    assert alert_engine(np.zeros(T, np.int8), rul, ev)["missed"]
    stale = np.zeros(T, np.int8); stale[50] = STALE           # silent link: stale inspection is a false alarm
    assert alert_engine(stale, rul, ev)["fa"] == 1
    assert alert_engine(stale, rul, replace_ev(ev))["fa"] == 0


def replace_ev(ev):
    from dataclasses import replace
    return replace(ev, stale_counts_as_alert=False)


def test_nasa_score_is_asymmetric():
    assert nasa_score([110], [100])[0] > nasa_score([90], [100])[0] > 0


def test_mqtt_schedule_roundtrip():
    X = np.random.default_rng(0).normal(size=(50, 4))
    arr = simulate_arrivals(50, Impairment("r", loss_model="ge", p=0.2, delay_median=2.0), np.random.default_rng(5))
    sched = build_schedule(7, X, arr)
    assert len(sched) == int((arr != LOST).sum())
    assert [e["deliver_at"] for e in sched] == sorted(e["deliver_at"] for e in sched)
    log = [{"engine": 7, "cycle": e["payload"]["cycle"], "arrival_cycle": e["deliver_at"]} for e in sched]
    assert (arrivals_from_log(log, 7, 50) == arr).all()


if __name__ == "__main__":
    fns = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for f in fns:
        f(); print("ok  ", f.__name__)
    print(f"{len(fns)} tests passed")
