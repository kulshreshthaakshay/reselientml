"""Small synchronous Python control surface for a trusted local operator."""

import time
import uuid
from pathlib import Path

from resilientml.config import Config, load
from resilientml.orchestration.commands import submit
from resilientml.records import read, rows

TERMINAL = ("COMPLETED", "FAILED", "TIMED_OUT", "CANCELLED")


def job(job_id: str) -> Path:
    """Resolve only known, non-symlink run directories."""
    path = Path("runs") / uuid.UUID(job_id).hex
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Unknown job {job_id}")
    return path


def get_job_status(job_id: str) -> dict:
    """Read latest supervisor state."""
    return read(job(job_id) / "status.json")


def list_workers(job_id: str) -> list:
    """Filter out stale generations and include heartbeat ages."""
    root = job(job_id)
    status = get_job_status(job_id)
    items = [read(p) for p in (root / "heartbeats").glob("rank_*.json")]
    return [
        dict(h, heartbeat_age=time.monotonic() - h["monotonic"])
        for h in items
        if h is not None and h["generation"] == status["generation"]
    ]


def timeline(root: Path, folder: str) -> list:
    """Merge streams by UTC across manual resumes."""
    return sorted(
        (e for path in (root / folder).glob("*.jsonl") for e in rows(path)),
        key=lambda e: e["timestamp"],
    )


def get_metrics(job_id: str) -> list:
    """Return all rank metrics including replayed updates."""
    return timeline(job(job_id), "metrics")


def get_events(job_id: str) -> list:
    """Return the job timeline."""
    return timeline(job(job_id), "events")


def list_checkpoints(job_id: str) -> list:
    """Return committed retained manifest entries."""
    return read(job(job_id) / "checkpoints/manifest.json", {}).get("checkpoints", [])


def inject_fault(job_id: str, fault_spec: dict, command_id: str | None = None) -> str:
    """Enqueue one validated command."""
    root = job(job_id)
    if get_job_status(job_id)["state"] in TERMINAL:
        raise ValueError("Job is no longer active")
    return submit(root, load(root / "config.yaml", hardware=False), fault_spec, command_id)


def request_checkpoint(job_id: str) -> str:
    """Request a safe-boundary snapshot."""
    return inject_fault(job_id, {"type": "checkpoint"})


def stop_job(job_id: str) -> str:
    """Request checkpoint and controlled shutdown."""
    return inject_fault(job_id, {"type": "stop"})


def launch_job(config: Config) -> dict:
    """Block until termination. Other processes may issue controls concurrently."""
    from resilientml.orchestration.supervisor import TrainingSupervisor

    return TrainingSupervisor(config).run()
