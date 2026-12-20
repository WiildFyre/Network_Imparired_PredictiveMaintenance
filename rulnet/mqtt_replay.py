"""Live MQTT validation (Sec. IV-C): replay one engine through a real broker.

The study itself runs on a virtual clock. This script pushes the *same* seeded
impairment schedule through Mosquitto (or any broker) so you can check that the
live pipeline reproduces the virtual-clock arrival cycles.

    mosquitto -p 1883 &
    python -m rulnet.mqtt_replay --impairment ge_20_delay1 --cycle-seconds 0.05

The pure helpers (`build_schedule`, `arrivals_from_log`) are unit-tested; the
broker I/O (`run_live`, needs `pip install paho-mqtt`) was NOT tested against a
broker in the authoring sandbox (none was installable there).

Design note: drops and delays are *emulated at the publisher* from the seeded
schedule (so live and virtual runs are comparable and repeatable); the broker and
subscriber then act as the real transport/logging path. QoS 1 retransmissions are
already folded into the schedule's delivery cycle.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .config import LOST, default_grid
from .data import SUBSET_SPECS, make_synthetic
from .impair import engine_rng, simulate_arrivals


def build_schedule(engine_id: int, X: np.ndarray, arrival: np.ndarray) -> list[dict]:
    """Messages that will be delivered, ordered by delivery cycle (ties by cycle)."""
    ev = [{"deliver_at": int(arrival[s]),
           "payload": {"engine": engine_id, "cycle": s, "x": X[s].tolist()}}
          for s in range(len(X)) if arrival[s] != LOST]
    return sorted(ev, key=lambda e: (e["deliver_at"], e["payload"]["cycle"]))


def arrivals_from_log(log: list[dict], engine_id: int, T: int) -> np.ndarray:
    """Rebuild the arrival-cycle array from subscriber log rows
    {engine, cycle, arrival_cycle}; never-received messages stay LOST."""
    arr = np.full(T, LOST, dtype=np.int64)
    for r in log:
        if r["engine"] == engine_id:
            arr[r["cycle"]] = min(arr[r["cycle"]], r["arrival_cycle"])
    return arr


def run_live(engine_id, X, arrival, host="localhost", port=1883, qos=1, cycle_seconds=0.05):
    import paho.mqtt.client as mqtt
    topic, log, t0 = f"cmapss/engine/{engine_id}", [], None
    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    def on_msg(_c, _u, msg):
        d = json.loads(msg.payload)
        log.append({"engine": d["engine"], "cycle": d["cycle"],
                    "arrival_cycle": int((time.time() - t0) / cycle_seconds)})

    sub.on_message = on_msg
    sub.connect(host, port); sub.subscribe(topic, qos=qos); sub.loop_start()
    pub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    pub.connect(host, port); pub.loop_start()
    time.sleep(0.5)
    t0 = time.time()
    for e in build_schedule(engine_id, X, arrival):
        time.sleep(max(0.0, t0 + e["deliver_at"] * cycle_seconds - time.time()))
        pub.publish(topic, json.dumps(e["payload"]), qos=qos)
    time.sleep(1.0)
    sub.loop_stop(); pub.loop_stop()
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impairment", default="ge_20_delay1")
    ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--cycle-seconds", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = next(g for g in default_grid() if g.name == a.impairment)
    eng = make_synthetic(1, *SUBSET_SPECS["FD001"], seed=1)[0]
    arr = simulate_arrivals(eng.T, cfg, engine_rng(a.seed, eng.uid, cfg.name))
    log = run_live(eng.uid, eng.sensors, arr, a.host, a.port, cfg.qos, a.cycle_seconds)
    live = arrivals_from_log(log, eng.uid, eng.T)
    same = float((live == arr).mean())
    print(f"messages delivered live: {len(log)} / virtual: {int((arr != LOST).sum())}; "
          f"identical arrival cycle for {same:.1%} of messages (timer jitter can shift a few by 1 cycle)")


if __name__ == "__main__":
    main()
