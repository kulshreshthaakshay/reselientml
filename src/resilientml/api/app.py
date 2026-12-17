"""HTTP and WebSocket transport for a single ResilientML service owner."""

import asyncio
import hmac
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    HTTPException,
    Path,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from starlette.exceptions import HTTPException as HTTPError

from . import stream
from .manager import Manager
from .schemas import (
    FINAL,
    Checkpoint,
    Command,
    Event,
    Fault,
    Health,
    Job,
    Launch,
    Metric,
    Resources,
    Settings,
    Summary,
    Worker,
)
from .storage import checkpoints, commands, directory, jobs, workers

JobID = Annotated[str, Path(pattern="^[a-f0-9]{32}$")]
Offset = Annotated[int, Query(ge=0, le=10_000_000)]
Limit = Annotated[int, Query(ge=1, le=200)]


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"status": status, "message": message}}, status_code=status)


class RateLimit:
    """Fixed-window per-peer and service-wide budgets, bounded key count."""

    def __init__(self, limit: int):
        self.limit = limit
        self.counts: dict[str, int] = {}
        self.minute = 0
        self.total = 0

    def allow(self, host: str) -> bool:
        minute = int(time.monotonic() // 60)
        if self.minute != minute:
            self.minute = minute
            self.counts.clear()
            self.total = 0
        if self.total >= self.limit * 10 or self.counts.get(host, 0) >= self.limit:
            return False
        self.total += 1
        self.counts[host] = self.counts.get(host, 0) + 1
        return True


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.environment()
    m = Manager(s)
    rate = RateLimit(s.requests)
    origins = [o.strip() for o in s.origins.split(",") if o.strip()]
    if "*" in origins:
        raise ValueError("Use explicit origins")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await m.open()
        try:
            yield
        finally:
            await m.close()

    app = FastAPI(title="ResilientML", version="1.0", lifespan=lifespan)
    app.state.manager = m
    api = APIRouter(prefix="/api/v1")

    @app.exception_handler(HTTPError)
    async def handle_http(request: Request, exc: HTTPError):
        return error(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def handle_invalid(request: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        return error(422, ".".join(map(str, first["loc"])) + ": " + first["msg"])

    @app.exception_handler(Exception)
    async def handle_failure(request: Request, exc: Exception):
        return error(500, "Internal service error")

    async def authorize(
        credentials: Annotated[
            HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
        ],
    ) -> None:
        if s.token and (
            not credentials
            or not hmac.compare_digest(credentials.credentials.encode(), s.token.encode())
        ):
            raise HTTPException(401, "Bearer token required")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path not in ("/api/v1/health", "/api/v1/ready") and not rate.allow(
            request.client.host if request.client else "local"
        ):
            return error(429, "Rate limit exceeded")
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and origin not in origins and origin != str(request.base_url).rstrip("/"):
                return error(403, "Origin denied")
            length = request.headers.get("content-length", "0")
            if (
                not length.isascii()
                or not length.isdigit()
                or len(length) > 5
                or int(length) > 4096
                or "transfer-encoding" in request.headers
            ):
                return error(413, "Expected a fixed body of at most 4096 bytes")
            if request.url.path.rstrip("/").endswith(("/stop", "/checkpoint")) and int(length):
                return error(422, "This operation takes no payload")
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @api.get("/health")
    async def health() -> Health:
        return Health(status="ok")

    @api.get("/ready")
    async def ready() -> Health:
        if not m.ready:
            raise HTTPException(503, "Unavailable")
        await m.db.run(select(1))
        return Health(status="ready")

    @api.get("/system/resources")
    async def resources() -> Resources:
        return Resources(
            cpu_workers=s.cpu_workers,
            cuda_devices=m.gpus,
            gpu_enabled=s.gpu,
            busy=bool(m.active),
            runtime_seconds=s.runtime,
            available_bytes=max(0, await m.space()),
        )

    @api.post("/jobs", dependencies=[Depends(authorize)], status_code=202, response_model=Job)
    async def launch(spec: Launch):
        return await m.launch(spec)

    @api.get("/jobs", response_model=list[Job])
    async def listing(offset: Offset = 0, limit: Limit = 50):
        return await m.db.run(
            select(jobs).order_by(jobs.c.created.desc()).offset(offset).limit(limit)
        )

    @api.get("/jobs/{job_id}", response_model=Job)
    async def details(job_id: JobID):
        return await m.get(job_id)

    @api.post(
        "/jobs/{job_id}/stop",
        dependencies=[Depends(authorize)],
        status_code=202,
        response_model=Job,
    )
    async def stop(job_id: JobID):
        return await m.stop(job_id)

    @api.post(
        "/jobs/{job_id}/faults",
        dependencies=[Depends(authorize)],
        status_code=202,
        response_model=Command,
    )
    async def fault(job_id: JobID, spec: Fault):
        return await m.command(
            job_id,
            spec.model_dump(exclude={"command_id"}, exclude_none=True),
            spec.command_id.hex if spec.command_id else None,
        )

    @api.post(
        "/jobs/{job_id}/checkpoint",
        dependencies=[Depends(authorize)],
        status_code=202,
        response_model=Command,
    )
    async def checkpoint(job_id: JobID):
        return await m.command(job_id, {"type": "checkpoint"})

    @api.get("/jobs/{job_id}/commands", response_model=list[Command])
    async def history(job_id: JobID, offset: Offset = 0, limit: Limit = 50):
        await m.get(job_id)
        return await m.db.run(
            select(commands)
            .where(commands.c.job_id == job_id)
            .order_by(commands.c.created.desc())
            .offset(offset)
            .limit(limit)
        )

    async def records(uid: str, folder: str, offset: int, limit: int):
        row = await m.get(uid)
        return await asyncio.to_thread(
            stream.page, directory(m.home, uid), row["config"]["world_size"], offset, limit, folder
        )

    @api.get("/jobs/{job_id}/metrics", response_model=list[Metric])
    async def metrics(job_id: JobID, offset: Offset = 0, limit: Limit = 50):
        return await records(job_id, "metrics", offset, limit)

    @api.get("/jobs/{job_id}/events", response_model=list[Event])
    async def events(job_id: JobID, offset: Offset = 0, limit: Limit = 50):
        return await records(job_id, "events", offset, limit)

    @api.get("/jobs/{job_id}/workers", response_model=list[Worker])
    async def ranks(job_id: JobID):
        await m.get(job_id)
        return await asyncio.to_thread(workers, directory(m.home, job_id))

    @api.get("/jobs/{job_id}/checkpoints", response_model=list[Checkpoint])
    async def snapshots(job_id: JobID):
        await m.get(job_id)
        return await asyncio.to_thread(checkpoints, directory(m.home, job_id))

    @api.get("/jobs/{job_id}/summary", response_model=Summary)
    async def summary(job_id: JobID):
        await m.get(job_id)
        data = await asyncio.to_thread(stream.summary, directory(m.home, job_id))
        if not data:
            raise HTTPException(404, "Summary unavailable")
        return data

    @app.websocket("/ws/v1/jobs/{job_id}")
    async def websocket(ws: WebSocket, job_id: JobID, after: Offset = 0):
        origin = ws.headers.get("origin")
        if (origin and origin not in origins) or not rate.allow(
            ws.client.host if ws.client else "local"
        ):
            await ws.close(code=1008)
            return
        queue = asyncio.Queue(maxsize=4)
        async with m.lock:
            if len(m.subscribers) >= s.sockets:
                await ws.close(code=1013)
                return
            try:
                row = await m.get(job_id)
            except HTTPException:
                await ws.close(code=1008)
                return
            m.subscribers[queue] = job_id
        try:
            await ws.accept()
            await follow(ws, m, row, after, queue)
        except (WebSocketDisconnect, TimeoutError):
            return
        finally:
            del m.subscribers[queue]

    app.include_router(api)
    return app


async def follow(ws: WebSocket, m: Manager, row: dict, after: int, queue: asyncio.Queue) -> None:
    uid = row["id"]
    root = directory(m.home, uid)
    world = row["config"]["world_size"]
    cursor = after

    async def send(message: dict):
        await asyncio.wait_for(ws.send_json(message), 5)

    count = await asyncio.to_thread(stream.length, root)
    if after > count:
        await ws.close(code=1008)
        return
    beats = [Worker(**w).model_dump() for w in await asyncio.to_thread(workers, root)]
    await send(
        stream.envelope(
            uid,
            cursor,
            "SNAPSHOT",
            {"job": Job(**row).model_dump(), "workers": beats, "latest": count},
        )
    )
    batch = []
    last = time.monotonic()
    while True:
        while cursor < count:
            if not batch or batch[0]["sequence"] != cursor + 1:
                batch = await asyncio.to_thread(
                    stream.page, root, world, cursor, min(128, count - cursor)
                )
            if not batch:
                await ws.close(code=1011)
                return
            for item in batch:
                await send(item)
                cursor = item["sequence"]
            batch = []
        if row["state"] in FINAL:
            result = await asyncio.to_thread(stream.summary, root)
            await send(
                stream.envelope(
                    uid, cursor, "TERMINAL", {"job": Job(**row).model_dump(), "summary": result}
                )
            )
            await ws.close()
            return
        if time.monotonic() - last >= 1:
            await send(
                stream.envelope(
                    uid, cursor, "HEARTBEAT", {"job": Job(**row).model_dump(), "workers": beats}
                )
            )
            last = time.monotonic()
        try:
            count, row, beats, batch = await asyncio.wait_for(queue.get(), 1)
        except TimeoutError:
            continue


app = create_app()
