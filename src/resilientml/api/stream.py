"""One tailer per running job. Persist only pointers for stable replay order."""

import json
import os
import struct
from contextlib import ExitStack
from pathlib import Path

from resilientml.records import read, utc

# source index, byte offset, byte length. Sequence is the one-based record number.
POINTER = struct.Struct("!BQI")


def sources(root: Path, world: int) -> list[Path]:
    paths = [root / "events/supervisor.jsonl", root / "events/commands.jsonl"]
    for rank in range(world):
        paths.extend(root / f"{folder}/rank_{rank}.jsonl" for folder in ("events", "metrics"))
    return paths


def envelope(uid: str, seq: int, kind: str, payload: dict) -> dict:
    return {
        "version": 1,
        "job_id": uid,
        "sequence": seq,
        "type": kind,
        "timestamp": payload.get("timestamp") or utc(),
        "payload": payload,
    }


def public_event(row: dict) -> dict:
    meta = {
        k: v for k, v in row["metadata"].items() if k not in {"pid", "args", "traceback", "worker"}
    }
    message = row["message"]
    if row["severity"] in ("ERROR", "CRITICAL"):
        message = row["event_type"].replace("_", " ").capitalize()
    return dict(row, metadata=meta, message=message)


def summary(root: Path) -> dict | None:
    data = read(root / "summary.json")
    if data:
        data.pop("reason", None)
    return data


class Tail:
    def __init__(self, root: Path, world: int):
        self.paths = sources(root, world)
        self.index = root / "stream.idx"
        self.ends = [0] * len(self.paths)
        self.count = 0
        if self.index.exists():
            with self.index.open("rb+") as f:
                while len(record := f.read(POINTER.size)) == POINTER.size:
                    i, start, size = POINTER.unpack(record)
                    self.ends[i] = max(self.ends[i], start + size)
                    self.count += 1
                f.truncate(self.count * POINTER.size)

    def advance(self, drain: bool = False) -> int:
        while self._batch() and drain:
            pass
        return self.count

    def _batch(self) -> bool:
        batch = []
        for i, path in enumerate(self.paths):
            if not path.exists():
                continue
            with path.open("rb") as f:
                f.seek(self.ends[i])
                while True:
                    start = f.tell()
                    line = f.readline()
                    if not line.endswith(b"\n"):
                        break
                    batch.append((json.loads(line)["timestamp"], i, start, len(line)))
                    if len(batch) >= 1024:
                        break
        if batch:
            with self.index.open("ab") as out:
                for _, i, start, size in sorted(batch):
                    out.write(POINTER.pack(i, start, size))
                    self.ends[i] = max(self.ends[i], start + size)
                out.flush()
                os.fsync(out.fileno())
            self.count += len(batch)
        return bool(batch)


def length(root: Path) -> int:
    try:
        return (root / "stream.idx").stat().st_size // POINTER.size
    except FileNotFoundError:
        return 0


def page(root: Path, world: int, after: int, limit: int, folder: str | None = None) -> list[dict]:
    """Seek directly for WS replay. REST offsets count only matching rows."""
    paths = sources(root, world)
    items = []
    if not length(root):
        return items
    with ExitStack() as stack:
        index = stack.enter_context((root / "stream.idx").open("rb"))
        readers = {}
        if not folder:
            index.seek(after * POINTER.size)
        while len(items) < limit and len(record := index.read(POINTER.size)) == POINTER.size:
            i, start, size = POINTER.unpack(record)
            path = paths[i]
            if folder:
                if path.parent.name != folder:
                    continue
                if after:
                    after -= 1
                    continue
            if i not in readers:
                readers[i] = stack.enter_context(path.open("rb"))
            f = readers[i]
            f.seek(start)
            row = json.loads(f.read(size))
            if path.parent.name == "events":
                row = public_event(row)
            items.append(
                row
                if folder
                else envelope(
                    root.name, index.tell() // POINTER.size, row.get("event_type", "METRIC"), row
                )
            )
    return items
