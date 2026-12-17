"""Linux process ownership across the supervisor, elastic agent and rank sessions."""

import asyncio
import os
import signal
import sys
from pathlib import Path


async def spawn(home: Path, uid: str, owner: str, cpu: bool) -> asyncio.subprocess.Process:
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "TMPDIR")
        if k in os.environ
    }
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(RML_OWNER=owner, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    with (home / "launches" / (uid + ".log")).open("xb") as log:
        return await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "resilientml.api.launch",
            str(os.getpid()),
            uid,
            cwd=home,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=asyncio.subprocess.STDOUT,
        )


def signal_owned(owner: str, sig: int) -> int:
    """Verify a private inherited nonce after opening a pidfd to avoid PID reuse."""
    marker = b"RML_OWNER=" + owner.encode()
    found = 0
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            fd = os.pidfd_open(int(proc.name))
            try:
                if marker in (proc / "environ").read_bytes().split(b"\0"):
                    signal.pidfd_send_signal(fd, sig)
                    found += 1
            finally:
                os.close(fd)
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            # Unrelated, inaccessible process or one already reaped.
            continue
    return found


async def reap(owner: str) -> None:
    # torchrun and its ranks can each create a session. killpg alone misses them.
    for _ in range(20):
        if not await asyncio.to_thread(signal_owned, owner, signal.SIGKILL):
            return
        await asyncio.sleep(0.1)
    raise RuntimeError("Could not clear owned training processes")
