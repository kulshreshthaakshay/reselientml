"""Internal foreground process. No shell or client-supplied arguments."""

import ctypes
import os
import signal
import sys
from pathlib import Path

from resilientml.config import load
from resilientml.orchestration.supervisor import TrainingSupervisor


def main() -> int:
    # Linux PR_SET_PDEATHSIG closes the gap if the API dies without shutdown.
    parent, uid = sys.argv[1:]
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "prctl")
    if os.getppid() != int(parent):
        return 130
    c = load(Path("launches") / f"{uid}.yaml", hardware=False)
    result = TrainingSupervisor(c, job_id=uid).run()
    return {"COMPLETED": 0, "TIMED_OUT": 124, "CANCELLED": 130, "FAILED": 1}[result["state"]]


if __name__ == "__main__":
    sys.exit(main())
