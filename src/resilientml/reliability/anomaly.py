"""Policy decisions based only on globally agreed signals."""

import statistics
from dataclasses import dataclass, field

from resilientml.config import Anomaly
from resilientml.records import Recorder, write


class SkipUpdate(Exception):
    """Discard the current window on every rank."""


@dataclass
class AnomalyDetector:
    """Bounded history excludes spikes until confirmed or cleared."""

    cfg: Anomaly
    log: Recorder
    history: list = field(default_factory=list)
    ema: float | None = None
    spikes: int = 0
    stagnant: int = 0
    low: float | None = None
    cooldown: int = 0
    overflows: int = 0

    def decide(self, reason: str, action: str, severity: str = "ERROR") -> None:
        """Abort stops the supervisor even if restart budget remains."""
        self.log.event("ANOMALY_DETECTED", reason, severity, action=action)
        if action == "abort" and self.log.rank == 0:
            write(self.log.root / "abort.json", {"reason": reason})
        if action in ("abort", "restart"):
            raise FloatingPointError(reason)
        if action == "skip":
            raise SkipUpdate(reason)

    def overflow(self) -> None:
        """Allow isolated FP16 scale reductions."""
        self.overflows += 1
        if self.overflows >= self.cfg.overflow_limit:
            self.decide("Repeated AMP overflow", self.cfg.invalid_action)
        else:
            self.log.event("AMP_OVERFLOW", "Skipping scaled update", "INFO")

    def observe(self, loss: float, norm: float, step: int) -> None:
        """Evaluate trends before applying gradients."""
        a = self.cfg
        self.overflows = 0
        self.ema = loss if self.ema is None else (1 - a.alpha) * self.ema + a.alpha * loss
        ready = step >= a.warmup and len(self.history) >= a.minimum
        spike = ready and loss > statistics.mean(self.history) + a.z * max(
            statistics.pstdev(self.history), 1e-6
        )
        self.spikes = self.spikes + 1 if spike else 0
        if not spike:
            self.history = (self.history + [loss])[-a.window :]
        if self.low is None or self.ema < self.low - a.stall_delta:
            self.low, self.stagnant = self.ema, 0
        else:
            self.stagnant += 1
        if self.cooldown:
            self.cooldown -= 1
            return
        if ready:
            reason = None
            if norm > a.norm_limit:
                reason = "Abnormal gradient norm"
            elif self.spikes >= a.consecutive:
                reason = "Persistent loss spikes"
            elif self.stagnant >= a.stall_steps:
                reason = "Loss plateau"
            if reason:
                self.cooldown = a.cooldown
                self.spikes = self.stagnant = 0
                self.decide(reason, a.trend_action, a.severity)
