"""TorchElastic worker entrypoint."""

import os
import sys
from pathlib import Path

from resilientml.config import load
from resilientml.distributed.context import group
from resilientml.records import Recorder
from resilientml.reliability.heartbeat import Heartbeat
from resilientml.training.trainer import Trainer


def main(root: Path) -> None:
    """Execute one worker generation."""
    c = load(root / "config.yaml", hardware=False)
    log = Recorder(
        root,
        int(os.environ["RANK"]),
        int(os.environ["TORCHELASTIC_RESTART_COUNT"]) + int(os.getenv("RML_OFFSET", "0")),
    )
    log.event("WORKER_STARTED", pid=os.getpid())
    try:
        with Heartbeat(log, c.observability.heartbeat) as beat, group(c, log):
            Trainer(c, root, log, beat).run()
    except Exception as exc:
        message = str(exc)
        category = "numerical" if isinstance(exc, FloatingPointError) else "infrastructure"
        if "timeout" in message.lower() or "timed out" in message.lower():
            category = "timeout"
        log.event("WORKER_FAILED", message, "ERROR", error=type(exc).__name__, category=category)
        raise


if __name__ == "__main__":
    main(Path(sys.argv[1]))
