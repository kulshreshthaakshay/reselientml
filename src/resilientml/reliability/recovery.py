"""TorchElastic owns process restarts. Workers own state restoration."""

from resilientml.records import read


class RecoveryManager:
    """Track one attempt per worker generation."""

    def __init__(self, trainer):
        self.t = trainer
        self.pending = False

    def begin(self) -> None:
        """Honor the explicit no-checkpoint policy."""
        t = self.t
        if not t.log.generation and not read(t.root / "metadata.json", {}).get("resume"):
            return
        self.pending = True
        t.log.event("WORKER_GROUP_RESTARTED")
        t.log.event("RECOVERY_STARTED")
        restored = t.checkpoints.restore()
        if restored is None:
            if t.c.recovery.missing == "fail":
                t.log.event("RECOVERY_FAILED", "No valid checkpoint", "ERROR")
                raise RuntimeError(
                    "No valid checkpoint. Select recovery.missing=initial to explicitly allow starting over"
                )
            t.log.event(
                "RESTART_FROM_INITIAL", "No valid checkpoint, using initial state", "WARNING"
            )
        if t.p.global_step >= t.c.training.max_steps:
            self.complete()

    def complete(self) -> None:
        """Transition on the first successful update, not just model load."""
        if self.pending:
            self.pending = False
            self.t.log.event("RECOVERY_COMPLETED")
