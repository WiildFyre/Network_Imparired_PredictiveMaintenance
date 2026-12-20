"""Constants and configuration dataclasses shared across the package."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

R_MAX = 125            # RUL cap used for training targets (Sec. III-A)
LOST = 10**9           # arrival "cycle" of a message that never arrives
DCAP = 50              # cap on time-since-last-observation features

NORMAL, WATCH, ALERT, STALE = 0, 1, 2, 3
STATE_NAMES = {NORMAL: "Normal", WATCH: "Watch", ALERT: "Alert", STALE: "Stale-Inspect"}


@dataclass(frozen=True)
class Impairment:
    """One network condition (Sec. IV-C). All time units are engine cycles.

    loss_model : "iid" (independent drops) or "ge" (Gilbert-Elliott bursts).
    p          : target *mean* loss rate. For "ge" the transition probabilities
                 are derived so the stationary loss equals p (isolates burstiness).
    mean_burst : mean length (cycles) of a bad-state sojourn for "ge".
    delay_*    : log-normal one-way delay; median 0 disables delay.
    qos        : 0 = at-most-once, 1 = retransmit after `rto` cycles, up to
                 `max_retries` times (at-least-once).
    outage_*   : optional total link failures (all transmissions dropped).
    """
    name: str
    family: str = "clean"
    loss_model: str = "iid"
    p: float = 0.0
    mean_burst: float = 5.0
    loss_good: float = 0.0
    loss_bad: float = 1.0
    p_gb: Optional[float] = None
    p_bg: Optional[float] = None
    delay_median: float = 0.0
    delay_sigma: float = 0.8
    qos: int = 0
    rto: int = 2
    max_retries: int = 3
    outage_rate: float = 0.0
    outage_len: float = 10.0

    def ge_transitions(self) -> tuple[float, float]:
        """Return (p_good->bad, p_bad->good)."""
        if self.p_gb is not None and self.p_bg is not None:
            return self.p_gb, self.p_bg
        span = self.loss_bad - self.loss_good
        pi_b = min(max((self.p - self.loss_good) / span, 0.0), 1.0)
        p_bg = 1.0 / self.mean_burst
        p_gb = 1.0 if pi_b >= 1 else p_bg * pi_b / (1.0 - pi_b)
        return min(p_gb, 1.0), p_bg

    def nominal_loss(self) -> float:
        """Stationary per-transmission loss probability (ignores outages/QoS)."""
        if self.loss_model == "iid":
            return self.p
        p_gb, p_bg = self.ge_transitions()
        pi_b = p_gb / (p_gb + p_bg)
        return pi_b * self.loss_bad + (1 - pi_b) * self.loss_good


@dataclass(frozen=True)
class PolicyParams:
    """Alert-policy parameters (Sec. III-C)."""
    H: int = 30            # critical threshold (cycles)
    persist_k: int = 3     # persistence policy: consecutive predictions
    A_max: int = 5         # staleness: max tolerated age before Stale-Inspect
    k_sigma: float = 0.5   # staleness: safety factor on sigma(age)
    sigma0: float = 1.0    # sigma(a) = sigma0 * a   (fallback when no model uncertainty)
    delta: float = 10.0    # Watch band above H


@dataclass(frozen=True)
class AlertEval:
    """Alert-metric definitions (Sec. III-B)."""
    H: int = 30
    margin: int = 10       # false alarm = alert onset while R > H + margin
    L_min: int = 5         # an alert must give >= L_min cycles of notice to count
    c_miss: float = 10.0
    c_false: float = 1.0
    stale_counts_as_alert: bool = True


def default_grid(quick: bool = False) -> list[Impairment]:
    clean = Impairment("clean", "clean")
    iid = lambda p, **kw: Impairment(f"iid_{int(p*100)}" + kw.pop("sfx", ""), kw.pop("family", "iid"),
                                     "iid", p=p, **kw)
    ge = lambda p, **kw: Impairment(f"ge_{int(p*100)}" + kw.pop("sfx", ""), kw.pop("family", "ge"),
                                    "ge", p=p, **kw)
    if quick:
        return [clean, iid(0.2), ge(0.2),
                Impairment("delay_m3", "delay", delay_median=3.0, delay_sigma=1.0),
                ge(0.2, sfx="_delay1", family="combined", delay_median=1.0)]
    grid = [clean]
    grid += [iid(p) for p in (0.05, 0.10, 0.20, 0.40)]
    grid += [ge(p) for p in (0.05, 0.10, 0.20, 0.40)]
    grid += [Impairment("delay_m1", "delay", delay_median=1.0, delay_sigma=0.8),
             Impairment("delay_m3", "delay", delay_median=3.0, delay_sigma=1.0)]
    grid += [ge(0.2, sfx="_delay1", family="combined", delay_median=1.0)]
    grid += [iid(0.2, sfx="_qos1", family="qos1", qos=1), iid(0.4, sfx="_qos1", family="qos1", qos=1),
             ge(0.2, sfx="_qos1", family="qos1", qos=1)]
    grid += [Impairment("outage", "outage", "iid", p=0.05, outage_rate=0.02, outage_len=15.0)]
    return grid


def validation_mix(grid: list[Impairment]) -> list[Impairment]:
    """Impairments used to tune policy parameters on validation engines."""
    wanted = {"iid_20", "ge_20", "delay_m3", "ge_20_delay1", "outage"}
    mix = [g for g in grid if g.name in wanted]
    return mix or [g for g in grid if g.name != "clean"][:3]
