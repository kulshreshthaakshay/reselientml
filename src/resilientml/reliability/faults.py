"""Rank-local injections, always scoped to the current job."""

import os
import signal
import time

import torch

from resilientml.checkpointing.manager import payload, verified
from resilientml.orchestration.commands import Inbox
from resilientml.records import atomic


class FaultInjector:
    """Apply a claimed action at its designated training boundary."""

    def __init__(self, t):
        self.t = t
        self.inbox = Inbox(t.log, t.c, t.device)
        self.cmd = None
        self.kind = None
        self.delay = 0.0

    def _ack(self, result: str = "applied") -> None:
        self.inbox.finish(self.cmd, result)
        self.t.log.event(
            "FAULT_INJECTED", self.kind, "WARNING", command_id=self.cmd["id"], result=result
        )
        self.kind = None

    def _kill(self):
        # The validated target sends a signal only to itself.
        self._ack("dispatching SIGKILL")
        os.kill(os.getpid(), signal.SIGKILL)

    def boundary(self) -> bool:
        """Return true for a coordinated stop."""
        self.delay = 0.0
        self.cmd = self.inbox.poll()
        self.kind = None
        if self.cmd is None:
            return False
        t = self.t
        spec = self.cmd["spec"]
        kind = spec["type"]
        if self.cmd["rank"] == t.rank:
            self.kind = kind
        try:
            if kind in ("checkpoint", "stop", "checkpoint_interruption"):
                t.beat.mark("CHECKPOINTING")
                t.checkpoints.save(
                    final=kind == "stop",
                    interrupt=self._kill if kind == "checkpoint_interruption" else None,
                )
                if t.rank == 0:
                    self.inbox.finish(self.cmd, "boundary completed")
                return kind == "stop"
            if self.kind == "worker_crash":
                self._kill()
            if self.kind == "checkpoint_corruption":
                manager = t.checkpoints
                items = manager.entries()
                if len(items) < 2:
                    raise RuntimeError("Corruption requires two committed checkpoints")
                verified(manager.directory, items[1])
                path = payload(manager.directory, items[0])
                if path.stat().st_nlink != 1:
                    raise ValueError("Refusing linked payload")
                atomic(path, b"corrupt")
                self._kill()
            if self.kind in ("hang", "straggler"):
                t.beat.muted = self.kind == "hang"
                self.delay = spec.get("duration_seconds", 5)
                self._ack(f"simulated worker delay {self.delay}s")
            return False
        except Exception as exc:
            if self.cmd["rank"] == t.rank:
                self.inbox.finish(self.cmd, str(exc), True)
            raise

    def pause(self) -> None:
        """Bounded worker sleep. A hang also suppresses heartbeat publication."""
        if self.delay:
            try:
                time.sleep(self.delay)
            finally:
                self.t.beat.muted = False

    def loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Poison only the selected rank before collective preflight."""
        if self.kind == "nan_loss":
            self._ack()
            return loss * float("nan")
        return loss

    @torch.no_grad()
    def gradients(self) -> None:
        """Modify a local gradient after DDP has synchronized."""
        if self.kind == "inf_gradient":
            next(self.t.raw.parameters()).grad.flatten()[0] = torch.inf
            self._ack()
