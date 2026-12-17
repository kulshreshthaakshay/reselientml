"""Validated, fully serializable single-node experiment profiles."""

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Model:
    """Decoder dimensions and regularization."""

    layers: int = 4
    dim: int = 256
    heads: int = 4
    context: int = 128
    dropout: float = 0.1
    expansion: int = 4


@dataclass
class Dataset:
    """Local corpus and deterministic loading."""

    path: str = "data-cache/input.txt"
    workers: int = 0
    sha256: str = ""


@dataclass
class Tokenizer:
    """Character vocabulary selection."""

    kind: str = "character"


@dataclass
class Training:
    """Update and evaluation budget."""

    batch_size: int = 32
    accumulation: int = 1
    max_steps: int = 1500
    seed: int = 42
    precision: str = "auto"
    validate_every: int = 100
    validation_batches: int = 10
    compile: bool = False


@dataclass
class Optimizer:
    """AdamW and global norm clipping."""

    lr: float = 0.0003
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    clip: float = 1.0


@dataclass
class Scheduler:
    """Linear warmup before cosine decay."""

    warmup: int = 50


@dataclass
class Distributed:
    """Fixed local worker group."""

    device: str = "auto"
    world_size: int = 1
    backend: str = "auto"
    timeout: int = 90


@dataclass
class Checkpointing:
    """Commit cadence and retention."""

    enabled: bool = True
    interval: int = 50
    keep: int = 3


@dataclass
class Recovery:
    """Elastic restart budget and missing-state policy."""

    max_restarts: int = 3
    missing: str = "fail"
    timeout: int = 180


@dataclass
class Anomaly:
    """Numerical and latency thresholds."""

    warmup: int = 20
    minimum: int = 10
    window: int = 50
    z: float = 5.0
    alpha: float = 0.1
    consecutive: int = 3
    cooldown: int = 10
    norm_limit: float = 100.0
    stall_steps: int = 100
    stall_delta: float = 0.001
    latency: float = 10.0
    invalid_action: str = "restart"
    trend_action: str = "monitor"
    severity: str = "WARNING"
    overflow_limit: int = 5


@dataclass
class Observability:
    """Console and heartbeat cadence."""

    log_every: int = 10
    heartbeat: float = 1.0
    stale: float = 30.0


@dataclass
class Benchmarking:
    """Paired trials and calibration."""

    repetitions: int = 1
    trigger_step: int = 120
    duration: float = 2.0
    warmup: int = 5
    measure: int = 20


@dataclass
class Runtime:
    """Independent job and shutdown deadlines."""

    timeout: float = 3600.0
    stop_grace: float = 30.0


@dataclass
class Config:
    """Complete resolved experiment contract."""

    model: Model = field(default_factory=Model)
    dataset: Dataset = field(default_factory=Dataset)
    tokenizer: Tokenizer = field(default_factory=Tokenizer)
    training: Training = field(default_factory=Training)
    optimizer: Optimizer = field(default_factory=Optimizer)
    scheduler: Scheduler = field(default_factory=Scheduler)
    distributed: Distributed = field(default_factory=Distributed)
    checkpointing: Checkpointing = field(default_factory=Checkpointing)
    recovery: Recovery = field(default_factory=Recovery)
    anomaly: Anomaly = field(default_factory=Anomaly)
    observability: Observability = field(default_factory=Observability)
    benchmarking: Benchmarking = field(default_factory=Benchmarking)
    runtime: Runtime = field(default_factory=Runtime)
    faults: list = field(default_factory=list)

    @property
    def global_batch(self) -> int:
        """Samples per successful full update."""
        return self.training.batch_size * self.training.accumulation * self.distributed.world_size

    def validate(self, hardware: bool = True) -> None:
        """Resolve auto selections before launch. Reject ambiguous or unsafe settings."""
        zero_ok = {
            "workers",
            "max_restarts",
            "warmup",
            "seed",
            "dropout",
            "weight_decay",
            "beta1",
            "beta2",
            "cooldown",
            "stall_delta",
        }
        for section, obj in vars(self).items():
            if section == "faults":
                continue
            for f in fields(obj):
                value = getattr(obj, f.name)
                if f.type is float and type(value) is int:
                    value = float(value)
                    setattr(obj, f.name, value)
                if type(value) is not f.type or (
                    f.type in (float, int)
                    and (
                        not math.isfinite(value)
                        or value < 0
                        or (value == 0 and f.name not in zero_ok)
                    )
                ):
                    raise ValueError(f"Invalid {section}.{f.name}: {value!r}")
        d, t, a = self.distributed, self.training, self.anomaly
        if (
            self.model.dim % self.model.heads
            or max(self.model.dropout, self.optimizer.beta1, self.optimizer.beta2) >= 1
        ):
            raise ValueError("dim must divide evenly by heads and probabilities must be < 1")
        if not self.dataset.path or self.tokenizer.kind != "character" or t.seed >= 2**32:
            raise ValueError("Check dataset path, character tokenizer and 32-bit seed")
        if (
            a.minimum > a.window
            or a.alpha > 1
            or self.observability.stale <= self.observability.heartbeat
        ):
            raise ValueError("Check anomaly window, EWMA alpha or heartbeat thresholds")
        for value, options in [
            (d.device, "auto cpu cuda"),
            (d.backend, "auto gloo nccl"),
            (t.precision, "auto fp32 fp16 bf16"),
            (self.recovery.missing, "fail initial"),
            (a.invalid_action, "skip restart abort"),
            (a.trend_action, "log monitor skip restart abort"),
            (a.severity, "INFO WARNING ERROR CRITICAL"),
        ]:
            if value not in options.split():
                raise ValueError(f"{value!r} must be one of {options}")
        if type(self.faults) is not list:
            raise ValueError("Expected a list of faults")
        for fault in self.faults:
            validate_fault(fault, self, scheduled=True)
        if not hardware:
            return
        import torch

        count = torch.cuda.device_count()
        if d.device == "auto":
            d.device = "cuda" if count >= d.world_size and d.backend != "gloo" else "cpu"
        cuda = d.device == "cuda"
        backend = "nccl" if cuda else "gloo"
        if d.backend not in ("auto", backend):
            raise ValueError(f"{d.device} requires {backend}")
        d.backend = backend
        if cuda and d.world_size > count:
            raise ValueError(f"Requested {d.world_size} GPUs, found {count}")
        if d.world_size > 1 and not getattr(torch.distributed, f"is_{backend}_available")():
            raise ValueError(f"{backend} unavailable")
        if t.precision == "auto":
            t.precision = "fp16" if cuda else "fp32"
        if not cuda and t.precision != "fp32":
            raise ValueError("CPU profile requires fp32")
        if t.precision == "bf16":
            unsupported = devices_without_native_bf16(d.world_size)
            if unsupported:
                raise ValueError(
                    f"BF16 requires native GPU support (compute capability >= 8.0). "
                    f"Unsupported CUDA device indices: {unsupported}. Use fp16 or fp32."
                )


def devices_without_native_bf16(world_size: int) -> list[int]:
    """Check the visible CUDA indices assigned to this single-node job after device-count validation."""
    import torch

    # PyTorch's default BF16 probe can also accept emulation.
    return [i for i in range(world_size) if torch.cuda.get_device_capability(i)[0] < 8]


FAULTS = (
    "worker_crash",
    "nan_loss",
    "inf_gradient",
    "straggler",
    "hang",
    "checkpoint_corruption",
    "checkpoint_interruption",
    "checkpoint",
    "stop",
)


def validate_fault(spec: dict, c: Config, scheduled: bool = False) -> None:
    """Accept only bounded, rank-addressed operations."""
    if (
        type(spec) is not dict
        or spec.keys() - {"type", "rank", "trigger_step", "repeat", "duration_seconds"}
        or spec.get("type") not in FAULTS
    ):
        raise ValueError("Invalid fault specification")
    rank = spec.get("rank", 0)
    step = spec.get("trigger_step", None if scheduled else 0)
    duration = spec.get("duration_seconds", 5)
    if (
        type(rank) != int
        or not 0 <= rank < c.distributed.world_size
        or type(step) != int
        or not 0 <= step < c.training.max_steps
        or spec.get("repeat", False) is not False
    ):
        raise ValueError("Invalid rank, trigger step or repeat. Only one-shot commands supported")
    if type(duration) not in (float, int) or not 0 < duration <= 3600:
        raise ValueError("Duration must be in (0,3600]")
    if spec["type"] == "stop" and rank:
        raise ValueError("Stop is a group command coordinated by rank zero")
    if spec["type"].startswith("checkpoint") and (rank or not c.checkpointing.enabled):
        raise ValueError("Checkpoint commands require rank 0 and checkpointing")


def load(path: Path, overrides: list[str] = (), hardware: bool = True) -> Config:
    """Merge partial YAML and dotted overrides into defaults."""
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise TypeError("Expected a YAML mapping")
    for item in overrides:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        if not isinstance(data.setdefault(section, {}), dict):
            raise TypeError(f"Expected a mapping for override section {section}")
        data[section][name] = yaml.safe_load(value)
    c = Config()
    for key, value in data.items():
        if key not in vars(c):
            raise ValueError(f"Unknown section {key}")
        setattr(c, key, value if key == "faults" else type(getattr(c, key))(**value))
    c.validate(hardware)
    return c


def dump(c: Config) -> str:
    """Produce a reusable resolved YAML profile."""
    return yaml.safe_dump(asdict(c), sort_keys=False)
