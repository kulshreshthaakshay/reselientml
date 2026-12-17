"""Local experiment layout and durable publication."""

import errno
import json
import os
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path


def utc() -> str:
    """UTC wall time for presentation."""
    return datetime.now(UTC).isoformat()


def sync_dir(path: Path) -> None:
    """Persist directory entries on filesystems supporting directory fsync."""
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    except OSError as e:
        if e.errno not in (errno.EINVAL, errno.ENOTSUP):
            raise
    finally:
        os.close(fd)


def atomic(path: Path, data: bytes) -> None:
    """Expose only complete file contents."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    sync_dir(path.parent)


def write(path: Path, value: object) -> None:
    """Publish strict JSON."""
    atomic(path, json.dumps(value, allow_nan=False).encode())


def read(path: Path, default=None):
    """Missing records can denote an experiment that has not reached a phase yet."""
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return default


def layout(root: Path) -> None:
    """Reserve a new namespace."""
    root.mkdir(parents=True)
    for sub in [
        "events",
        "logs",
        "metrics",
        "checkpoints",
        "heartbeats",
        "benchmarks",
        "plots",
        "commands/pending",
        "commands/claimed",
        "commands/completed",
        "commands/failed",
    ]:
        (root / sub).mkdir(parents=True)


def repair_tail(path: Path) -> None:
    """Remove only an incomplete final line before the next exclusive writer starts."""
    if not path.exists():
        return
    with path.open("rb+") as stream:
        length = stream.seek(0, os.SEEK_END)
        end = length
        while end:
            start = max(0, end - 4096)
            stream.seek(start)
            last = stream.read(end - start).rfind(b"\n")
            if last != -1:
                if start + last + 1 != length:
                    stream.truncate(start + last + 1)
                return
            end = start
        stream.truncate(0)


def append(path: Path, row: dict) -> None:
    """Append a single JSONL record."""
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def rows(path: Path) -> list[dict]:
    """Ignore an unfinished final line while tailing a live stream."""
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


class Recorder:
    """One event stream per writer."""

    def __init__(self, root: Path, rank: int = -1, generation: int = 0):
        self.root, self.rank, self.generation = root, rank, generation
        self.step = 0
        self.name = f"rank_{rank}" if rank >= 0 else "supervisor"
        self.start = read(root / "metadata.json", {}).get("start", time.monotonic())
        if rank >= 0 and generation:
            for folder in ("events", "metrics"):
                repair_tail(root / folder / f"{self.name}.jsonl")

    def base(self) -> dict:
        """Identity shared by event and metric records."""
        return {
            "schema_version": 1,
            "experiment_id": self.root.name,
            "rank": self.rank,
            "generation": self.generation,
            "global_step": self.step,
            "timestamp": utc(),
            "elapsed": time.monotonic() - self.start,
        }

    def event(self, kind: str, message: str = "", severity: str = "INFO", **metadata) -> None:
        """Emit a structured event with optional terminal output."""
        if severity not in ("INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(severity)
        row = dict(
            self.base(),
            event_id=uuid.uuid4().hex,
            event_type=kind,
            severity=severity,
            message=message or kind.replace("_", " ").capitalize(),
            metadata=metadata,
        )
        append(self.root / "events" / f"{self.name}.jsonl", row)
        if self.rank <= 0 or severity != "INFO":
            print(f"[{self.name} g{self.generation} step={self.step}] {kind} {message}", flush=True)
