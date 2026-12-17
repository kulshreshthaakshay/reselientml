"""Liveness is independent from forward progress."""

import os
import threading
import time

from resilientml.records import Recorder, utc, write


def stale_reason(row: dict, now: float, stale: float, timeout: float) -> str | None:
    """Allow long initialization, validation, communication and persistence phases."""
    if now - row["monotonic"] > stale:
        return "missing heartbeat"
    limit = (
        timeout
        if row["state"]
        in ("INITIALIZING", "VALIDATING", "CHECKPOINTING", "RESTORING_CHECKPOINT", "COMMUNICATING")
        else stale
    )
    if now - row["progress_time"] > limit:
        return "no progress in " + row["state"]
    return None


class Heartbeat:
    """A background publisher can remain live while the training thread is blocked."""

    def __init__(self, log: Recorder, interval: float):
        self.log, self.interval = log, interval
        self.path = log.root / "heartbeats" / f"rank_{log.rank}.json"
        self.lock = threading.Lock()
        self.step = log.step
        self.state = "INITIALIZING"
        self.last = None
        self.progress = time.monotonic()
        self.stop = threading.Event()
        self.muted = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.error = None
        self.sent = self.progress

    def mark(self, state: str, completed: bool = False) -> None:
        """Called only from the training thread."""
        if self.error:
            raise RuntimeError("Heartbeat publisher failed") from self.error
        with self.lock:
            self.state = state
            self.step = self.log.step
            self.progress = time.monotonic()
            if completed:
                self.last = utc()

    def publish(self) -> None:
        """Atomically replace this worker's current generation."""
        with self.lock:
            row = self.log.base()
            row.update(
                global_step=self.step,
                pid=os.getpid(),
                local_rank=self.log.rank,
                state=self.state,
                monotonic=time.monotonic(),
                last_completed=self.last,
                progress_time=self.progress,
            )
        # Filesystem latency must not block the training thread.
        write(self.path, row)
        self.sent = row["monotonic"]

    def _loop(self):
        try:
            while not self.stop.wait(self.interval):
                if not self.muted:
                    self.publish()
        except (OSError, ValueError, TypeError) as exc:
            self.error = exc

    def __enter__(self):
        self.publish()
        self.thread.start()
        return self

    def __exit__(self, kind, value, tb):
        self.stop.set()
        self.thread.join()
        if kind is None:
            self.mark("EXITED")
            self.publish()
