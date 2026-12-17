"""Public contracts. Only server-owned configuration reaches the launcher."""

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    home: Path = Path("service-data")
    configs: Path = Path("configs")
    token: str = Field(default="", repr=False)
    origins: str = ""
    gpu: bool = False
    cpu_workers: int = Field(2, ge=1, le=8)
    runtime: int = Field(600, ge=1, le=3600)
    grace: int = Field(15, ge=1, le=60)
    retain: int = Field(10, ge=1, le=100)
    disk_mb: int = Field(2048, ge=1)
    cooldown: int = Field(15, ge=1)
    requests: int = Field(120, ge=1)
    sockets: int = Field(8, ge=1, le=64)

    @classmethod
    def environment(cls) -> Self:
        import os

        return cls.model_validate(
            {
                k: os.environ["RML_" + k.upper()]
                for k in cls.model_fields
                if "RML_" + k.upper() in os.environ
            }
        )


class State(StrEnum):
    QUEUED = "QUEUED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    RECOVERING = "RECOVERING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


FINAL = {State.COMPLETED, State.STOPPED, State.FAILED}


class Launch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    profile: Literal["cpu_demo", "quick"] = "cpu_demo"
    device: Literal["cpu", "cuda"] = "cpu"
    world_size: int = Field(2, ge=1, le=8)


class Fault(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    type: Literal[
        "worker_crash", "nan_loss", "straggler", "checkpoint_corruption", "checkpoint_interruption"
    ]
    rank: int = Field(0, ge=0, le=7, strict=True)
    duration_seconds: float | None = Field(None, gt=0, le=10, strict=True)
    command_id: UUID | None = None

    @model_validator(mode="after")
    def validate_target(self) -> Self:
        if self.type != "straggler" and self.duration_seconds is not None:
            raise ValueError("Duration only applies to stragglers")
        if self.type.startswith("checkpoint") and self.rank:
            raise ValueError("Checkpoint commands require rank zero")
        return self


class Job(BaseModel):
    id: str
    config: Launch
    state: State
    created: str
    started: str | None
    finished: str | None
    exit_code: int | None
    reason: str | None
    artifact_dir: str
    generation: int
    global_step: int


class Command(BaseModel):
    id: str
    job_id: str
    spec: dict
    status: Literal["pending", "claimed", "completed", "failed", "unresolved", "expired"]
    created: str
    executed: str | None
    result: str | None


class Record(BaseModel):
    timestamp: str
    rank: int
    generation: int
    global_step: int


class Metric(Record):
    model_config = ConfigDict(extra="allow")
    loss: float
    lr: float
    step_seconds: float
    tokens_per_second: float
    worker_state: str


class Event(Record):
    event_id: str
    event_type: str
    severity: str
    message: str
    metadata: dict


class Worker(Record):
    state: str
    heartbeat_age: float


class Checkpoint(BaseModel):
    id: str
    timestamp: str
    step: int
    size: int
    sha256: str
    final: bool
    best: bool


class Summary(BaseModel):
    model_config = ConfigDict(extra="allow")
    state: str
    runtime_seconds: float
    lost_steps: int
    recomputed_steps: int


class Resources(BaseModel):
    cpu_workers: int
    cuda_devices: int
    gpu_enabled: bool
    busy: bool
    runtime_seconds: int
    available_bytes: int


class Health(BaseModel):
    status: Literal["ok", "ready"]
