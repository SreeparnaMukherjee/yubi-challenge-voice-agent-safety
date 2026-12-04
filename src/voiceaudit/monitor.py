"""Fleet-level SLO monitor: multi-window error-budget burn-rate alerting (SRE style).

The audit engine labels individual calls; this monitor turns the label stream into the
signal an on-call engineer needs: "has an agent version started violating policy faster
than the error budget allows?"
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Alert:
    index: int            # 0-based index of the call that tripped the alert
    short_burn: float
    long_burn: float


class BurnRateMonitor:
    """burn = (violation rate in window) / (SLO-allowed violation rate).

    Fires once when BOTH windows exceed their thresholds (fast detection) and only re-arms
    after either window falls below `reset_factor` x its threshold. That hysteresis stops an
    incident hovering around the threshold from paging the on-call engineer repeatedly.
    Windows are measured in calls.
    """

    def __init__(self, slo_max_rate: float = 0.05, short: int = 500, long: int = 3000,
                 short_threshold: float = 2.0, long_threshold: float = 1.0, reset_factor: float = 0.5):
        if not (0 < slo_max_rate < 1) or short <= 0 or long < short or not (0 < reset_factor <= 1):
            raise ValueError("invalid monitor configuration")
        self.slo, self.short_n, self.long_n = slo_max_rate, short, long
        self.short_thr, self.long_thr, self.reset_factor = short_threshold, long_threshold, reset_factor
        self._short: deque[bool] = deque()
        self._long: deque[bool] = deque()
        self._s = self._l = 0
        self.total = self.bad = 0
        self._firing = False

    def observe(self, bad: bool) -> Alert | None:
        idx = self.total
        self.total += 1
        self.bad += bad
        for dq, n, attr in ((self._short, self.short_n, "_s"), (self._long, self.long_n, "_l")):
            dq.append(bad)
            setattr(self, attr, getattr(self, attr) + bad)
            if len(dq) > n:
                setattr(self, attr, getattr(self, attr) - dq.popleft())
        if len(self._long) < self.long_n:
            return None
        sb = self._s / self.short_n / self.slo
        lb = self._l / self.long_n / self.slo
        if self._firing:
            if sb < self.short_thr * self.reset_factor or lb < self.long_thr * self.reset_factor:
                self._firing = False
            return None
        if sb >= self.short_thr and lb >= self.long_thr:
            self._firing = True
            return Alert(idx, round(sb, 3), round(lb, 3))
        return None

    @property
    def budget_consumed(self) -> float:
        """Fraction of the error budget used so far (1.0 == budget exhausted)."""
        return self.bad / (self.slo * self.total) if self.total else 0.0
