"""Trusted local, single-consumer command spool."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
import fcntl
import os
import uuid
from pathlib import Path

from resilientml.config import Config, validate_fault
from resilientml.records import Recorder, read, sync_dir, utc, write


def submit(root: Path, c: Config, spec: dict, command_id: str | None = None) -> str:
    """Idempotently publish a caller-supplied UUID or a new one."""
    validate_fault(spec, c)
    uid = uuid.UUID(command_id).hex if command_id else uuid.uuid4().hex
    folder = root / "commands"
    name = uid + ".json"
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for state in ("pending", "claimed", "completed", "failed"):
            old = read(folder / state / name)
            if old:
                if old["spec"] != spec:
                    raise ValueError("Conflicting command ID")
                return uid
        record = {
            "id": uid,
            "experiment_id": root.name,
            "created": utc(),
            "spec": spec,
            "rank": spec.get("rank", 0),
            "trigger_step": spec.get("trigger_step", 0),
            "status": "pending",
            "executed": None,
            "result": None,
        }
        write(folder / "pending" / name, record)
        status = read(root / "status.json", {})
        log = Recorder(root, -2, status.get("generation", 0))
        log.step = status.get("global_step", 0)
        log.name = "commands"
        log.event(
            "FAULT_REQUESTED"
            if spec["type"] not in ("checkpoint", "stop")
            else spec["type"].upper() + "_REQUESTED",
            command=record,
        )
    return uid


class Inbox:
    """Rank zero durably claims before sharing a command with all workers."""

    def __init__(self, log: Recorder, c: Config, device: torch.device):
        self.log, self.c, self.device = log, c, device
        self.folder = log.root / "commands"
        self.first_poll = True

    def poll(self) -> dict | None:
        """One command per boundary. Empty polls exchange only a flag."""
        cmd = None
        if self.log.rank == 0:
            pending = self.folder / "pending"
            candidates = []
            # Stop is idempotent and remains in force across elastic retries.
            # Explicit manual resume starts a new launch and clears that intent.
            if self.first_poll:
                self.first_poll = False
                offset = read(self.log.root / "metadata.json", {}).get("offset", 0)
                for path in (self.folder / "claimed").glob("*.json"):
                    row = read(path)
                    if row["spec"]["type"] == "stop" and row.get("generation", -1) >= offset:
                        cmd = row
                        break
            for path in pending.glob("*.json"):
                row = read(path)
                if row["trigger_step"] <= self.log.step:
                    candidates.append((row["spec"]["type"] != "stop", row["created"], path, row))
            if candidates and cmd is None:
                _, _, path, cmd = min(candidates)
                validate_fault(cmd["spec"], self.c)
                if (
                    cmd["experiment_id"] != self.log.root.name
                    or uuid.UUID(cmd["id"]).hex + ".json" != path.name
                ):
                    raise ValueError("Foreign command")
                dest = self.folder / "claimed" / path.name
                # Persist the generation before moving so a crash immediately
                # after the rename cannot leave an unidentifiable stop.
                cmd.update(status="claimed", generation=self.log.generation, step=self.log.step)
                write(path, cmd)
                os.replace(path, dest)
                sync_dir(dest.parent)
                sync_dir(pending)

        import torch
        import torch.distributed as dist

        if dist.is_initialized():
            flag = torch.tensor(int(cmd is not None), device=self.device)
            dist.broadcast(flag, 0)
            if flag.item():
                box = [cmd]
                dist.broadcast_object_list(box, src=0)
                cmd = box[0]
        return cmd

    def finish(self, cmd: dict, result: str, failed: bool = False) -> None:
        """Keep the claim as a permanent deduplication tombstone."""
        status = "failed" if failed else "completed"
        write(
            self.folder / status / (cmd["id"] + ".json"),
            dict(cmd, status=status, result=result, executed=utc()),
        )
