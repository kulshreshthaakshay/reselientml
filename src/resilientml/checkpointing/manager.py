"""Immutable generations. The manifest is the only commit point."""

import hashlib
import io
import os
import random
import re
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from resilientml.distributed.context import ranks
from resilientml.records import read, sync_dir, utc, write

if TYPE_CHECKING:
    from resilientml.training.trainer import Trainer

VERSION = 1


def payload(directory: Path, entry: dict) -> Path:
    """Confine manifest references to regular local generations."""
    name = entry["path"]
    if (
        not re.fullmatch(r"checkpoint_step_[0-9]+_[a-f0-9]{32}\.pt", name)
        or directory.is_symlink()
        or (directory / name).is_symlink()
    ):
        raise ValueError("Unsafe checkpoint path")
    return directory / name


def verified(directory: Path, entry: dict) -> bytes:
    """Check the exact bytes that will be decoded."""
    data = payload(directory, entry).read_bytes()
    if (
        not entry["committed"]
        or len(data) != entry["size"]
        or hashlib.sha256(data).hexdigest() != entry["sha256"]
    ):
        raise ValueError("Checkpoint checksum mismatch")
    return data


def decode(data: bytes) -> dict:
    """Only called for verified payloads of a trusted local experiment."""
    return torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")


def finite(tree) -> bool:
    """Batch finite checks so checkpointing synchronizes once per device."""
    checks: dict[torch.device, list[torch.Tensor]] = {}
    pending = [tree]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
        elif torch.is_tensor(value):
            if value.is_floating_point() or value.is_complex():
                checks.setdefault(value.device, []).append(torch.isfinite(value).all())
        elif isinstance(value, float) and not np.isfinite(value):
            return False
    return all(torch.stack(flags).all().item() for flags in checks.values())


def local_state(t: "Trainer") -> dict:
    """Convert NumPy RNG to primitives compatible with restricted loading."""
    kind, keys, index, flag, cache = np.random.get_state()
    return {
        "progress": asdict(t.p),
        "detector": {
            key: value for key, value in vars(t.detector).items() if key not in ("log", "cfg")
        },
        "rank": t.rank,
        "python": random.getstate(),
        "numpy": (kind, keys.tolist(), index, flag, cache),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if t.device.type == "cuda" else None,
    }


class CheckpointManager:
    """Synchronously snapshot replicated state and each rank's exact cursor."""

    def __init__(self, t: "Trainer"):
        self.t = t
        self.directory = t.root / "checkpoints"
        self.manifest = self.directory / "manifest.json"

    def entries(self) -> list:
        """Newest first, excluding any uncommitted payload."""
        manifest = read(self.manifest)
        if manifest is None:
            return []
        if manifest.get("version") != VERSION or not isinstance(manifest.get("checkpoints"), list):
            raise ValueError("Unsupported or malformed checkpoint manifest")
        return [entry for entry in manifest["checkpoints"] if entry.get("committed") is True]

    def save(self, best: bool = False, final: bool = False, interrupt=None) -> None:
        """Wait for all ranks at the boundary and until publication finishes."""
        t = self.t
        if not t.c.checkpointing.enabled:
            return
        t.log.event("CHECKPOINT_STARTED")
        start = time.monotonic()
        try:
            states = ranks(local_state(t))
            if any(s["progress"] != states[0]["progress"] for s in states):
                raise RuntimeError("Diverging rank progress")
            if t.rank == 0:
                state = {
                    "version": VERSION,
                    "experiment_id": t.root.name,
                    "world_size": t.world,
                    "config": asdict(t.c),
                    "tokenizer": asdict(t.vocab),
                    "model": t.raw.state_dict(),
                    "optimizer": t.opt.state_dict(),
                    "scheduler": t.scheduler.state_dict(),
                    "scaler": t.scaler.state_dict(),
                    "ranks": states,
                }
                if not finite(state):
                    raise FloatingPointError("Invalid snapshot")
                self._commit(state, best, final, interrupt, start)
            # On writer failure torchrun tears down waiting peers.
            # Release peers with a tensor instead of serializing a second object.
            if t.world > 1:
                torch.distributed.broadcast(torch.tensor(t.p.global_step, device=t.device), 0)
        except Exception as exc:
            t.log.event("CHECKPOINT_FAILED", str(exc), "ERROR")
            raise

    def _commit(self, state: dict, best: bool, final: bool, interrupt, start: float) -> None:
        t = self.t
        uid = uuid.uuid4().hex
        step = t.p.global_step
        path = self.directory / f"checkpoint_step_{step:06d}_{uid}.pt"
        begin = time.monotonic()
        buf = io.BytesIO()
        torch.save(state, buf)
        data = buf.getvalue()
        serialized = time.monotonic()
        tmp = self.directory / f".{uid}.tmp"
        with tmp.open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        written = time.monotonic()
        digest = hashlib.sha256(data).hexdigest()
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
            raise OSError("Checkpoint read-back failed")
        checked = time.monotonic()
        os.replace(tmp, path)
        sync_dir(self.directory)
        if interrupt:
            interrupt()
        entry = {
            "id": uid,
            "step": step,
            "timestamp": utc(),
            "size": len(data),
            "sha256": digest,
            "version": VERSION,
            "committed": True,
            "path": path.name,
            "best": best,
            "final": final,
            "serialization_seconds": serialized - begin,
            "write_seconds": written - serialized,
            "verification_seconds": checked - written,
        }
        old = self.entries()
        # Clear superseded pins only in the newly published manifest.
        for item in old:
            if best:
                item["best"] = False
            if final:
                item["final"] = False
        items = [entry, *old]
        keep = [
            e for i, e in enumerate(items) if i < t.c.checkpointing.keep or e["best"] or e["final"]
        ]
        write(self.manifest, {"version": VERSION, "checkpoints": keep})
        t.log.event("CHECKPOINT_COMMITTED", commit_seconds=time.monotonic() - start, **entry)
        for e in old:
            if e not in keep:
                payload(self.directory, e).unlink(missing_ok=True)

    def restore(self) -> int | None:
        """Fall back on integrity failure. Never reinterpret incompatible state."""
        t = self.t
        start = time.monotonic()
        entries = self.entries()
        # All ranks must make the same number of integrity votes, including
        # when one reader sees an empty manifest or a missing payload.
        if any(view != entries for view in ranks(entries)):
            raise RuntimeError("Inconsistent checkpoint manifests across ranks")
        for e in entries:
            data = None
            try:
                data = verified(self.directory, e)
            except (OSError, ValueError) as exc:
                t.log.event("CHECKPOINT_CORRUPTED", str(exc), "WARNING", path=e["path"])
            if not all(ranks(data is not None)):
                continue
            checked = time.monotonic()
            s = decode(data)
            if (
                e["version"] != VERSION
                or s["version"] != VERSION
                or s["config"] != asdict(t.c)
                or s["world_size"] != t.world
                or s["experiment_id"] != t.root.name
                or s["tokenizer"] != asdict(t.vocab)
            ):
                raise ValueError(
                    "Incompatible checkpoint configuration, vocabulary, experiment or topology"
                )
            if len(s["ranks"]) != t.world or any(
                state["rank"] != rank or state["progress"]["global_step"] != e["step"]
                for rank, state in enumerate(s["ranks"])
            ):
                raise ValueError("Inconsistent checkpoint rank or step")
            t.raw.load_state_dict(s["model"])
            t.opt.load_state_dict(s["optimizer"])
            t.scheduler.load_state_dict(s["scheduler"])
            t.scaler.load_state_dict(s["scaler"])
            local = s["ranks"][t.rank]
            t.p = type(t.p)(**local["progress"])
            for key, value in local.get("detector", {}).items():
                if key in vars(t.detector) and key not in ("log", "cfg"):
                    setattr(t.detector, key, value)
            t.batches.close()
            t.batches = t._batches()
            t.log.step = t.p.global_step

            random.setstate(local["python"])
            np.random.set_state(local["numpy"])
            torch.set_rng_state(local["cpu"])
            if local["cuda"] is not None:
                torch.cuda.set_rng_state(local["cuda"])
            t.log.event(
                "CHECKPOINT_RESTORED",
                f"step={t.log.step}",
                path=e["path"],
                restore_seconds=time.monotonic() - start,
                verification_seconds=checked - start,
            )
            return t.log.step
        return None
