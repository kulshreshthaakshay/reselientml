"""Single-writer admission, supervision and durable command reconciliation."""

import asyncio
import fcntl
import json
import logging
import secrets
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import select

from resilientml.config import Config, dump, load
from resilientml.orchestration.commands import submit
from resilientml.records import atomic, read, utc

from . import processes, stream
from .schemas import FINAL, Launch, Settings, State, Worker
from .storage import (
    Database,
    checkpoints,
    commands,
    directory,
    jobs,
    remaining,
    remove_artifacts,
    workers,
)

log = logging.getLogger("uvicorn.error")

ACTIVE = {
    "INITIALIZING": State.STARTING,
    "TRAINING": State.RUNNING,
    "CHECKPOINTING": State.RUNNING,
    "FAILURE_DETECTED": State.RECOVERING,
    "RESTARTING": State.RECOVERING,
    "RESTORING_CHECKPOINT": State.RECOVERING,
    "STOPPING": State.STOPPING,
}
TERMINAL = {
    "COMPLETED": State.COMPLETED,
    "CANCELLED": State.STOPPED,
    "FAILED": State.FAILED,
    "TIMED_OUT": State.FAILED,
}


def profile(s: Settings, spec: Launch) -> Config:
    if spec.profile == "cpu_demo" and spec.device != "cpu":
        raise HTTPException(422, "Use quick for CUDA")
    if spec.device == "cuda" and not s.gpu:
        raise HTTPException(403, "GPU disabled")
    if spec.device == "cpu" and spec.world_size > s.cpu_workers:
        raise HTTPException(422, "CPU worker limit exceeded")
    try:
        c = load(
            s.configs / (spec.profile + ".yaml"),
            [
                f"distributed.device={spec.device}",
                f"distributed.world_size={spec.world_size}",
                f"runtime.timeout={s.runtime}",
                f"runtime.stop_grace={s.grace}",
            ],
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return c


def command_result(root: Path, uid: str, final: bool) -> dict:
    for state in ("completed", "failed", "claimed", "pending"):
        item = read(root / "commands" / state / (uid + ".json"))
        if item:
            if final and state in ("claimed", "pending"):
                state = "unresolved" if state == "claimed" else "expired"
            return {
                "status": state,
                "executed": item.get("executed"),
                "result": item.get("result") if state != "failed" else "Command failed",
            }
    return {"status": "expired" if final else "pending"}


class Manager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.home = settings.home.resolve()
        self.db = Database(self.home)
        self.lock = asyncio.Lock()
        self.active: str | None = None
        self.task: asyncio.Task | None = None
        self.stop_at: float | None = None
        self.ready = False
        self.subscribers: dict[asyncio.Queue, str] = {}
        self.gpus = 0

    async def open(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lease = (self.home / ".api.lock").open("a")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in ("runs", "launches", "data-cache"):
                path = self.home / name
                if path.is_symlink():
                    raise RuntimeError("Unsafe service directory")
                path.mkdir(exist_ok=True)
            await asyncio.to_thread(self.db.initialize)
            if self.settings.gpu:
                import torch

                self.gpus = await asyncio.to_thread(torch.cuda.device_count)
            for row in await self.db.run(select(jobs).where(jobs.c.state.not_in(FINAL))):
                await processes.reap(row["owner"])
                root = directory(self.home, row["id"])
                tail = await asyncio.to_thread(stream.Tail, root, row["config"]["world_size"])
                await self.finish(row["id"], tail, None, row["reason"] or "Backend restarted")
            self.ready = True
        except BaseException:
            self.lease.close()
            await asyncio.to_thread(self.db.engine.dispose)
            raise

    async def close(self) -> None:
        self.ready = False
        try:
            async with self.lock:
                if self.active and self.stop_at is None and self.task and not self.task.done():
                    await self._stop(self.active)
        finally:
            try:
                if self.task:
                    await self.task
            finally:
                await asyncio.to_thread(self.db.engine.dispose)
                self.lease.close()

    async def get(self, uid: str) -> dict:
        rows = await self.db.run(select(jobs).where(jobs.c.id == uid))
        if not rows:
            raise HTTPException(404, "Unknown job")
        return rows[0]

    async def change(self, uid: str, state: State, **values) -> None:
        await self.db.run(jobs.update().where(jobs.c.id == uid).values(state=state, **values))
        log.info(json.dumps({"event": "job_state", "job_id": uid, "state": state}))

    async def space(self) -> int:
        return await asyncio.to_thread(remaining, self.home, self.settings.disk_mb)

    async def prune(self) -> None:
        old = await self.db.run(
            select(jobs.c.id).where(jobs.c.state.in_(FINAL)).order_by(jobs.c.created)
        )
        count = len(old)
        for row in old:
            if count < self.settings.retain and await self.space() > 0:
                break
            uid = row["id"]
            if uid in self.subscribers.values():
                continue
            await asyncio.to_thread(remove_artifacts, self.home, uid)
            await self.db.run(jobs.delete().where(jobs.c.id == uid))
            count -= 1
        if count >= self.settings.retain or await self.space() <= 0:
            raise HTTPException(507, "Artifact storage full")

    async def launch(self, spec: Launch) -> dict:
        async with self.lock:
            if not self.ready:
                raise HTTPException(503, "Unavailable")
            if self.active:
                raise HTTPException(409, "Training capacity exhausted")
            c = await asyncio.to_thread(profile, self.settings, spec)
            await self.prune()
            uid = uuid4().hex
            owner = secrets.token_hex(32)
            await asyncio.to_thread(
                atomic, self.home / "launches" / (uid + ".yaml"), dump(c).encode()
            )
            await self.db.run(
                jobs.insert().values(
                    id=uid,
                    config=spec.model_dump(),
                    created=utc(),
                    owner=owner,
                    state=State.QUEUED,
                    artifact_dir="runs/" + uid,
                )
            )
            self.active = uid
            self.stop_at = None
            self.task = asyncio.create_task(self.run(uid, owner, c))
            return await self.get(uid)

    async def refresh(self, uid: str, final: bool = False) -> list[dict]:
        rows = await self.db.run(
            select(commands).where(
                commands.c.job_id == uid, commands.c.status.in_(["pending", "claimed"])
            )
        )
        root = directory(self.home, uid)
        pending = []
        for row in rows:
            result = await asyncio.to_thread(command_result, root, row["id"], final)
            if result["status"] != row["status"]:
                await self.db.run(
                    commands.update()
                    .where(commands.c.job_id == uid, commands.c.id == row["id"])
                    .values(**result)
                )
            if result["status"] in ("pending", "claimed"):
                pending.append(row)
        return pending

    async def publish(self, uid: str, spec: dict, cid: str) -> dict:
        root = directory(self.home, uid)
        c = await asyncio.to_thread(load, root / "config.yaml", hardware=False)
        row = {
            "job_id": uid,
            "id": cid,
            "status": "pending",
            "spec": spec,
            "created": utc(),
            "executed": None,
            "result": None,
        }
        await self.db.run(commands.insert().values(**row))
        try:
            await asyncio.to_thread(submit, root, c, spec, cid)
        except Exception:
            await self.db.run(
                commands.update()
                .where(commands.c.job_id == uid, commands.c.id == cid)
                .values(status="failed", result="Publication failed")
            )
            raise
        log.info(
            json.dumps(
                {
                    "event": "command_accepted",
                    "job_id": uid,
                    "command_id": cid,
                    "action": spec["type"],
                }
            )
        )
        return row

    async def command(self, uid: str, spec: dict, cid: str | None = None) -> dict:
        async with self.lock:
            job = await self.get(uid)
            if cid:
                existing = await self.db.run(
                    select(commands).where(commands.c.job_id == uid, commands.c.id == cid)
                )
                if existing:
                    if existing[0]["spec"] != spec:
                        raise HTTPException(409, "Command ID conflict")
                    return existing[0]
            root = directory(self.home, uid)
            status = await asyncio.to_thread(read, root / "status.json", {})
            if (
                uid != self.active
                or self.stop_at
                or job["state"] != State.RUNNING
                or status.get("state") not in ("TRAINING", "CHECKPOINTING")
            ):
                raise HTTPException(409, "Job is not running")
            if spec.get("rank", 0) >= job["config"]["world_size"]:
                raise HTTPException(422, "Rank outside worker group")
            if await self.refresh(uid):
                raise HTTPException(409, "Another command is pending")
            kind = spec["type"]
            recent = await self.db.run(
                select(commands)
                .where(commands.c.job_id == uid)
                .order_by(commands.c.created.desc())
                .limit(1)
            )
            if recent:
                previous = recent[0]
                prev = previous["spec"]
                elapsed = time.time() - datetime.fromisoformat(previous["created"]).timestamp()
                cooldown = (
                    1
                    if prev["type"] == "checkpoint"
                    else max(
                        self.settings.cooldown,
                        prev.get("duration_seconds", 5) if prev["type"] == "straggler" else 0,
                    )
                )
                if elapsed < cooldown:
                    raise HTTPException(429, "Command cooldown")
            if kind not in ("straggler", "checkpoint"):
                count = len(await asyncio.to_thread(checkpoints, root))
                if count < (2 if kind == "checkpoint_corruption" else 1):
                    raise HTTPException(409, "Wait for committed checkpoints")
            return await self.publish(uid, spec, cid or uuid4().hex)

    async def stop(self, uid: str) -> dict:
        async with self.lock:
            row = await self.get(uid)
            if (
                self.active != uid
                or self.stop_at is not None
                or row["state"] in FINAL | {State.STOPPING}
            ):
                raise HTTPException(409, "Job cannot be stopped")
            await self._stop(uid)
            return await self.get(uid)

    async def _stop(self, uid: str) -> None:
        self.stop_at = time.monotonic()
        await self.change(uid, State.STOPPING)
        root = directory(self.home, uid)
        status = await asyncio.to_thread(read, root / "status.json", {})
        if status.get("state") in ACTIVE:
            await self.publish(uid, {"type": "stop"}, uuid4().hex)
        else:
            self.stop_at -= self.settings.grace

    async def notify(self, uid: str, tail: stream.Tail, previous: int) -> None:
        queues = [q for q, j in self.subscribers.items() if j == uid]
        if not queues:
            return
        row = await self.get(uid)
        root = directory(self.home, uid)
        beats = [Worker(**w).model_dump() for w in await asyncio.to_thread(workers, root)]
        batch = await asyncio.to_thread(
            stream.page,
            root,
            row["config"]["world_size"],
            previous,
            min(256, tail.count - previous),
        )
        for q in queues:
            if q.full():
                q.get_nowait()
            q.put_nowait((tail.count, row, beats, batch))

    async def finish(
        self, uid: str, tail: stream.Tail, code: int | None, reason: str | None
    ) -> None:
        root = directory(self.home, uid)
        status = await asyncio.to_thread(read, root / "status.json", {})
        state = TERMINAL.get(status.get("state"), State.FAILED)
        if (
            reason in ("Runtime exceeded", "Disk limit exceeded", "Supervision error")
            or state == State.COMPLETED
            and code not in (0, None)
        ):
            state = State.FAILED
        elif state == State.FAILED and self.stop_at and status.get("state") not in TERMINAL:
            state = State.STOPPED
        if status.get("state") == "TIMED_OUT":
            reason = "Runtime exceeded"
        previous = tail.count
        await asyncio.to_thread(tail.advance, True)
        await self.refresh(uid, True)
        await self.change(
            uid,
            state,
            finished=utc(),
            exit_code=code,
            reason=(reason or "Training failed") if state == State.FAILED else None,
            generation=status.get("generation", 0),
            global_step=status.get("global_step", 0),
        )
        await self.notify(uid, tail, previous)

    async def run(self, uid: str, owner: str, c: Config) -> None:
        root = directory(self.home, uid)
        tail = stream.Tail(root, c.distributed.world_size)
        proc = None
        reason = None
        try:
            async with self.lock:
                if self.stop_at is not None:
                    return
                await self.change(uid, State.STARTING, started=utc())
                deadline = time.monotonic() + self.settings.runtime
                proc = await processes.spawn(self.home, uid, owner, c.distributed.device == "cpu")
            reason = await self.monitor(uid, tail, proc, deadline)
            if reason:
                # The supervisor sees SIGTERM as cancellation. Preserve the service deadline
                # decision even if the API dies between signal delivery and collecting exit.
                async with self.lock:
                    self.stop_at = time.monotonic()
                    await self.change(uid, State.STOPPING, reason=reason)
        except Exception:
            log.exception(json.dumps({"event": "monitor_error", "job_id": uid}))
            reason = "Supervision error"
        finally:
            try:
                if proc and proc.returncode is None:
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        log.info('{"event":"supervisor_already_exited"}')
                    try:
                        await asyncio.wait_for(proc.wait(), 6)
                    except TimeoutError:
                        log.warning('{"event":"forcing_process_cleanup"}')
                        if proc.returncode is None:
                            proc.kill()
                await processes.reap(owner)
                code = await proc.wait() if proc else None
                async with self.lock:
                    await self.finish(uid, tail, code, reason)
                    self.active = None
            except Exception:
                self.ready = False
                log.exception('{"event":"cleanup_failed"}')
                raise

    async def monitor(
        self, uid: str, tail: stream.Tail, proc: asyncio.subprocess.Process, deadline: float
    ) -> str | None:
        root = directory(self.home, uid)
        state = State.STARTING
        last_check = 0
        while proc.returncode is None:
            now = time.monotonic()
            if now >= deadline:
                return "Runtime exceeded"
            if self.stop_at and now - self.stop_at >= self.settings.grace:
                return None
            check = now - last_check >= 1
            if check:
                last_check = now
                if await self.space() <= 0:
                    return "Disk limit exceeded"
            previous = tail.count
            await asyncio.to_thread(tail.advance)
            status = await asyncio.to_thread(read, root / "status.json", {})
            target = ACTIVE.get(status.get("state"), state)
            async with self.lock:
                if not self.stop_at and (target != state or check):
                    values = {
                        "generation": status.get("generation", 0),
                        "global_step": status.get("global_step", 0),
                    }
                    if target != state:
                        await self.change(uid, target, **values)
                        state = target
                    else:
                        await self.db.run(jobs.update().where(jobs.c.id == uid).values(**values))
                await self.refresh(uid)
            if check or previous != tail.count:
                await self.notify(uid, tail, previous)
            try:
                await asyncio.wait_for(proc.wait(), 0.2)
            except TimeoutError:
                continue
        return None
