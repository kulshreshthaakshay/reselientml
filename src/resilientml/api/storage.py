"""Short SQLite transactions off the event loop. The engine owns detailed records."""

import asyncio
import re
import shutil
import time
from pathlib import Path

import sqlalchemy as sa

from resilientml.records import read

metadata = sa.MetaData()
jobs = sa.Table(
    "jobs",
    metadata,
    sa.Column("id", sa.String, primary_key=True),
    sa.Column("config", sa.JSON, nullable=False),
    sa.Column("state", sa.String, index=True, nullable=False),
    sa.Column("created", sa.String, index=True, nullable=False),
    sa.Column("started", sa.String),
    sa.Column("finished", sa.String),
    sa.Column("exit_code", sa.Integer),
    sa.Column("reason", sa.String),
    sa.Column("artifact_dir", sa.String, nullable=False),
    sa.Column("generation", sa.Integer, default=0),
    sa.Column("global_step", sa.Integer, default=0),
    sa.Column("owner", sa.String, nullable=False),
)
commands = sa.Table(
    "commands",
    metadata,
    sa.Column("job_id", sa.String, sa.ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True),
    sa.Column("id", sa.String, primary_key=True),
    sa.Column("created", sa.String, index=True, nullable=False),
    sa.Column("spec", sa.JSON, nullable=False),
    sa.Column("status", sa.String, nullable=False),
    sa.Column("executed", sa.String),
    sa.Column("result", sa.String),
)


class Database:
    def __init__(self, home: Path):
        self.engine = sa.create_engine(sa.URL.create("sqlite", database=str(home / "jobs.sqlite3")))

        @sa.event.listens_for(self.engine, "connect")
        def setup(connection, record):
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=5000")

    def initialize(self) -> None:
        with self.engine.begin() as db:
            db.exec_driver_sql("PRAGMA journal_mode=WAL")
            metadata.create_all(db)

    async def run(self, statement) -> list[dict]:
        def transaction():
            with self.engine.begin() as db:
                result = db.execute(statement)
                return [dict(r) for r in result.mappings()] if result.returns_rows else []

        return await asyncio.to_thread(transaction)


def directory(home: Path, uid: str) -> Path:
    if not re.fullmatch("[a-f0-9]{32}", uid):
        raise ValueError("Invalid job ID")
    root = home / "runs" / uid
    if root.resolve() != root:
        raise ValueError("Unsafe run directory")
    return root


def workers(root: Path) -> list[dict]:
    generation = read(root / "status.json", {}).get("generation")
    items = []
    for path in sorted((root / "heartbeats").glob("rank_*.json")):
        h = read(path)
        if h and h["generation"] == generation:
            items.append(dict(h, heartbeat_age=max(0, time.monotonic() - h["monotonic"])))
    return items


def checkpoints(root: Path) -> list[dict]:
    return read(root / "checkpoints/manifest.json", {}).get("checkpoints", [])


def remaining(home: Path, limit: int) -> int:
    used = 0
    for p in home.rglob("*"):
        try:
            used += p.lstat().st_size
        except FileNotFoundError:
            continue  # Concurrent rename or retention.
    return min(limit * 1024**2 - used, shutil.disk_usage(home).free - 64 * 1024**2)


def remove_artifacts(home: Path, uid: str) -> None:
    root = directory(home, uid)
    if root.exists():
        shutil.rmtree(root)
    for suffix in (".log", ".yaml"):
        (home / "launches" / (uid + suffix)).unlink(missing_ok=True)
