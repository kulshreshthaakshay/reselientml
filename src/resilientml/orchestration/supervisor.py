"""Linux process supervision. Only the elastic agent replaces workers."""

import fcntl
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from copy import deepcopy
from pathlib import Path

from resilientml.config import Config, dump, load
from resilientml.observability.metrics import summarize
from resilientml.orchestration.commands import submit
from resilientml.orchestration.control import TERMINAL, job, timeline
from resilientml.records import Recorder, atomic, layout, read, utc, write
from resilientml.reliability.heartbeat import stale_reason


def child_of(pid: int, agent: int) -> bool:
    """Never trust a PID supplied by a heartbeat alone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return stat[0] != "Z" and int(stat[1]) == agent
    except (FileNotFoundError, ProcessLookupError):
        return False


def terminate(proc: subprocess.Popen) -> None:
    """Let the agent reap first. Retain handles for separately sessioned workers."""
    if proc.poll() is not None:
        return
    handles = []
    todo = [proc.pid]
    while todo:
        parent = todo.pop()
        try:
            children = Path(f"/proc/{parent}/task/{parent}/children").read_text().split()
        except FileNotFoundError:
            continue
        for child in map(int, children):
            try:
                fd = os.pidfd_open(child)
            except ProcessLookupError:
                continue
            if child_of(child, parent):
                handles.append(fd)
                todo.append(child)
            else:
                os.close(fd)
    try:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
        for fd in handles:
            try:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                continue
        proc.wait(timeout=5)
    finally:
        for fd in handles:
            os.close(fd)


class TrainingSupervisor:
    """Hold one runs-directory lease while enforcing bounded job lifetime."""

    def __init__(self, c: Config, resume: str | None = None, *, job_id: str | None = None):
        self.c, self.resume = deepcopy(c), resume
        if resume and job_id:
            raise ValueError("Cannot assign a new ID on resume")
        uid = uuid.UUID(job_id) if job_id else uuid.uuid4()
        self.root = job(resume) if resume else Path("runs") / uid.hex
        self.state = "IDLE"
        self.proc = None
        self.failed_at = None
        self.stop_at = None
        self.failure_generation = None
        self.offset = 0
        self.reason = ""

    def transition(self, state: str) -> None:
        """Terminal states are absorbing within one launch."""
        if self.state in TERMINAL:
            raise RuntimeError("Job already finished")
        self.state = state
        write(self.root / "status.json", dict(self.log.base(), state=state, reason=self.reason))

    def run(self) -> dict:
        """Acquire a process-safe lease prior to preparing data or running torchrun."""
        self.root.parent.mkdir(exist_ok=True)
        with (self.root.parent / ".active").open("a") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another job is active in runs/") from exc
            if threading.current_thread() is not threading.main_thread():
                return self._run()
            # Route normal service shutdown through the same cleanup as Ctrl-C.
            previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
            try:
                return self._run()
            finally:
                signal.signal(signal.SIGTERM, previous)

    def _run(self) -> dict:
        start = time.monotonic()
        c, root = self.c, self.root
        if self.resume:
            # Reject incompatible manual resumes before replacing any history.
            c.validate()
            original = load(root / "config.yaml", hardware=False)
            if Path(c.dataset.path).resolve() == Path(original.dataset.path):
                c.dataset.path = original.dataset.path
                c.dataset.sha256 = c.dataset.sha256 or original.dataset.sha256
            if c != original:
                raise ValueError("Resume requires the original resolved configuration")
            prior = read(root / "status.json")
            if prior["state"] not in TERMINAL:
                raise RuntimeError("Only terminal jobs may be resumed")
            self.offset = (
                max([prior["generation"], *[e["generation"] for e in timeline(root, "events")]]) + 1
            )
            for name in ("summary.json", "metadata.json", "abort.json"):
                if (root / name).exists():
                    (root / name).rename(root / f"{self.offset}-{name}")
        else:
            layout(root)
        self.log = Recorder(root, generation=self.offset)
        self.log.start = start
        atomic(root / "config.yaml", dump(c).encode())
        self.transition("INITIALIZING")
        self.log.event("JOB_CREATED", f"job_id={root.name}")
        state = "FAILED"
        metadata = {
            "start": start,
            "timestamp": utc(),
            "resume": bool(self.resume),
            "offset": self.offset,
            "python": platform.python_version(),
            "host": platform.platform(),
        }
        write(root / "metadata.json", metadata)
        try:
            c.validate()
            import torch

            from resilientml.data.corpus import corpus

            vocab, _, _ = corpus(c, root)
            metadata.update(
                torch=str(torch.__version__),
                vocabulary=len(vocab.chars),
                global_batch_size=c.global_batch,
                world_size=c.distributed.world_size,
                device=c.distributed.device,
                gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            )
            write(root / "metadata.json", metadata)
            atomic(root / "config.yaml", dump(c).encode())
            if not self.resume:
                for spec in c.faults:
                    submit(root, c, spec)
            if time.monotonic() - start >= c.runtime.timeout:
                state = "TIMED_OUT"
            else:
                args = [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc-per-node={c.distributed.world_size}",
                    f"--max-restarts={c.recovery.max_restarts}",
                    "--monitor-interval=.2",
                    "-m",
                    "resilientml.worker",
                    str(root.resolve()),
                ]
                self.log.event("JOB_STARTED", args=args)
                with (root / "logs/torchrun.log").open("a") as out:
                    self.proc = subprocess.Popen(
                        args,
                        env=dict(
                            os.environ,
                            RML_OFFSET=str(self.offset),
                            PYTHONUNBUFFERED="1",
                            OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS", "1"),
                        ),
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    state = self._monitor(start)
        except KeyboardInterrupt:
            state = "CANCELLED"
            self.reason = "Interrupted by operator"
        except Exception as exc:
            self.reason = str(exc)
            self.log.event("SUPERVISOR_ERROR", str(exc), "ERROR", traceback=traceback.format_exc())
            raise
        finally:
            if self.proc:
                terminate(self.proc)
            self.log.event("JOB_" + state, self.reason, "ERROR" if state == "FAILED" else "INFO")
            summary = dict(
                self.log.base(),
                state=state,
                reason=self.reason,
                runtime_seconds=time.monotonic() - start,
                exit_code=self.proc.returncode if self.proc else None,
            )
            try:
                summary.update(summarize(root, self.offset))
                write(root / "summary.json", summary)
            finally:
                # Readers that observe a terminal state can now drain final events.
                self.transition(state)
        return summary

    def _failure(self, reason: str, rank: int) -> None:
        if self.failure_generation != self.log.generation:
            self.failure_generation = self.log.generation
            self.failed_at = self.failed_at or time.monotonic()
            self.transition("FAILURE_DETECTED")
            self.log.event("WORKER_FAILED", reason, "ERROR", affected_rank=rank)
            self.transition("RESTARTING")

    def _monitor(self, start: float) -> str:
        c, root = self.c, self.root
        positions = {}
        last_seen = {}
        while True:
            now = time.monotonic()
            if now - start > c.runtime.timeout:
                self.reason = "Overall timeout"
                return "TIMED_OUT"
            if (root / "abort.json").exists():
                self.reason = read(root / "abort.json")["reason"]
                return "FAILED"
            if self.failed_at and now - self.failed_at > c.recovery.timeout:
                self.reason = "Recovery deadline exceeded"
                self.log.event("RECOVERY_FAILED", self.reason, "ERROR")
                return "FAILED"
            if self.stop_at and now - self.stop_at > c.runtime.stop_grace:
                self.reason = "Stop grace exceeded"
                return "CANCELLED"
            for path in (root / "commands" / folder for folder in ("pending", "claimed")):
                if self.stop_at:
                    break
                for command_file in path.glob("*.json"):
                    row = read(command_file)
                    if (
                        row
                        and row["spec"]["type"] == "stop"
                        and (
                            (path.name == "pending" and row["trigger_step"] <= self.log.step)
                            or (path.name == "claimed" and row.get("generation", -1) >= self.offset)
                        )
                        and not self.stop_at
                    ):
                        self.stop_at = now
            # Poll before draining logs. Once exit is visible, no worker
            # can publish a STOPPED event after the final read.
            code = self.proc.poll()
            for path in (root / "events").glob("rank_*.jsonl"):
                with path.open() as stream:
                    stream.seek(positions.get(path, 0))
                    while (line := stream.readline()).endswith("\n"):
                        positions[path] = stream.tell()
                        e = json.loads(line)
                        if e["generation"] >= self.offset:
                            self._observe(e)
            if code is not None:
                if code:
                    self.reason = f"torchrun exit {code}, see {root}/logs/torchrun.log"
                    self.log.event(
                        "RECOVERY_FAILED" if self.failed_at else "WORKER_FAILED",
                        self.reason,
                        "ERROR",
                    )
                    return "FAILED"
                return "CANCELLED" if self.state == "STOPPING" else "COMPLETED"
            if self.state == "INITIALIZING" and now - start > c.recovery.timeout:
                self.reason = "Initialization deadline exceeded"
                self.log.event("WORKER_HEARTBEAT_MISSED", self.reason, "ERROR")
                return "FAILED"
            for rank in range(c.distributed.world_size):
                path = root / "heartbeats" / f"rank_{rank}.json"
                h = read(path)
                key = (self.log.generation, rank)
                if h is not None and h["generation"] == self.log.generation:
                    last_seen[key] = h
                else:
                    # A file can disappear during replacement. Its last successful
                    # publication still expires, even if the file stays absent.
                    h = last_seen.get(key)
                if (
                    not h
                    or h["state"] == "EXITED"
                    or self.failure_generation == self.log.generation
                ):
                    continue
                pid = h["pid"]
                if not child_of(pid, self.proc.pid):
                    self._failure("Worker exited", h["rank"])
                    break
                deadline = (
                    c.distributed.timeout if h["state"] == "INITIALIZING" else c.recovery.timeout
                )
                reason = stale_reason(h, now, c.observability.stale, deadline)
                if reason:
                    self.log.event("WORKER_HEARTBEAT_MISSED", reason, "ERROR", worker=h)
                    self._failure(reason, h["rank"])
                    try:
                        fd = os.pidfd_open(pid)
                        try:
                            if child_of(pid, self.proc.pid):
                                signal.pidfd_send_signal(fd, signal.SIGKILL)
                        finally:
                            os.close(fd)
                    except ProcessLookupError:
                        continue
            time.sleep(0.05)

    def _observe(self, e: dict) -> None:
        if e["generation"] < self.log.generation:
            return
        if e["generation"] > self.log.generation:
            self._failure("Replacement generation observed", e["rank"])
            self.log.generation = e["generation"]
            self.transition("RESTORING_CHECKPOINT")
        kind = e["event_type"]
        if kind == "WORKER_FAILED":
            self._failure(e["message"], e["rank"])
        if e["rank"] != 0:
            return
        self.log.step = e["global_step"]
        if kind == "RECOVERY_STARTED":
            self.transition("RESTORING_CHECKPOINT")
        if kind == "RECOVERY_COMPLETED":
            self.failed_at = None
        if (
            kind in ("TRAINING_STARTED", "TRAINING_STEP_COMPLETED", "RECOVERY_COMPLETED")
            and not self.failed_at
        ):
            self.transition("TRAINING")
        if kind == "CHECKPOINT_STARTED" and self.state == "TRAINING":
            self.transition("CHECKPOINTING")
        if kind == "CHECKPOINT_COMMITTED" and self.state == "CHECKPOINTING":
            self.transition("TRAINING")
        if kind == "STOPPED":
            self.transition("STOPPING")
        if kind in (
            "TRAINING_STEP_COMPLETED",
            "CHECKPOINT_RESTORED",
            "RECOVERY_COMPLETED",
            "CHECKPOINT_COMMITTED",
            "ANOMALY_DETECTED",
            "TRAINING_STARTED",
        ):
            print(
                f"[g{self.log.generation} step={self.log.step}] {kind} {e['message']}", flush=True
            )
