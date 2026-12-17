"""Training state and optimizer boundaries."""

import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

from resilientml.checkpointing.manager import CheckpointManager
from resilientml.config import Config
from resilientml.data.corpus import corpus
from resilientml.distributed.context import reduce
from resilientml.models.transformer import GPT
from resilientml.observability.gpu import GPUMonitor
from resilientml.records import Recorder, append
from resilientml.reliability.anomaly import AnomalyDetector, SkipUpdate
from resilientml.reliability.faults import FaultInjector
from resilientml.reliability.heartbeat import Heartbeat
from resilientml.reliability.recovery import RecoveryManager


@dataclass
class Progress:
    """Counters reflect consumed batches, including skipped update windows."""

    microbatches: int = 0
    attempted: int = 0
    successful: int = 0
    global_step: int = 0
    epoch: int = 0
    position: int = 0
    samples: int = 0
    tokens: int = 0
    best: float | None = None
    last_loss: float | None = None


def factor(step: int, warmup: int, total: int) -> float:
    """LambdaLR indexes the rate for the upcoming update starting at zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, total - warmup))))


class Trainer:
    """Own the model, optimizer, RNG streams and consumed data cursor."""

    def __init__(
        self, c: Config, root: Path, log: Recorder | None = None, heartbeat: Heartbeat | None = None
    ):
        self.c, self.root = c, root
        self.log = log or Recorder(root, 0)
        self.beat = heartbeat or Heartbeat(self.log, c.observability.heartbeat)
        self.detector = AnomalyDetector(c.anomaly, self.log)
        self.rank = self.log.rank
        self.world = c.distributed.world_size
        self.device = torch.device(c.distributed.device)
        self.gpu = GPUMonitor(self.device.type == "cuda")
        self.fault = FaultInjector(self)
        t, o = c.training, c.optimizer
        random.seed(t.seed)
        np.random.seed(t.seed)
        torch.manual_seed(t.seed)
        self.vocab, self.train, self.val = corpus(c)
        self.raw = GPT(c.model, len(self.vocab.chars)).to(self.device)
        self.model = torch.compile(self.raw) if t.compile else self.raw
        if self.world > 1:
            self.model = DDP(
                self.model, device_ids=[self.rank] if self.device.type == "cuda" else None
            )
        torch.manual_seed(t.seed + self.rank)
        self.opt = torch.optim.AdamW(
            self.raw.parameters(), lr=o.lr, betas=(o.beta1, o.beta2), weight_decay=o.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda i: factor(i, c.scheduler.warmup, t.max_steps)
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=t.precision == "fp16")
        self.p = Progress()
        self.batches = self._batches()
        self.checkpoints = CheckpointManager(self)
        self.recovery = RecoveryManager(self)

    def autocast(self):
        """Match the resolved device precision."""
        precision = self.c.training.precision
        return torch.amp.autocast(
            self.device.type,
            dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
            enabled=precision != "fp32",
        )

    def _batches(self):
        t = self.c.training
        sampler = DistributedSampler(self.train, self.world, self.rank, seed=t.seed, drop_last=True)
        while True:
            sampler.set_epoch(self.p.epoch)
            batches = BatchSampler(sampler, t.batch_size, drop_last=True)
            # Worker prefetch cannot advance the consumed cursor or model RNG.
            loader = DataLoader(
                self.train,
                batch_sampler=islice(batches, self.p.position, None),
                num_workers=self.c.dataset.workers,
                # Forking after initializing CUDA, Gloo or the heartbeat thread
                # can leave a child holding a lock whose owner no longer exists.
                multiprocessing_context="spawn" if self.c.dataset.workers else None,
                pin_memory=self.device.type == "cuda",
                generator=torch.Generator().manual_seed(t.seed + self.p.epoch),
            )
            for x, y, ids in loader:
                self.p.position += 1
                yield (
                    x.to(self.device, non_blocking=True),
                    y.to(self.device, non_blocking=True),
                    ids,
                )
            self.p.position = 0
            self.p.epoch += 1

    @torch.no_grad()
    def validate(self) -> float:
        """Score a deterministic prefix of validation data."""
        self.raw.eval()
        t = self.c.training
        # Keep the evaluated token budget fixed under strong scaling.
        n = min(len(self.val), t.validation_batches * self.c.global_batch)
        totals = torch.zeros(2, device=self.device, dtype=torch.float64)
        try:
            for x, y, _ in DataLoader(
                self.val,
                sampler=range(self.rank, n, self.world),
                batch_size=t.batch_size,
                generator=torch.Generator(),
            ):
                with self.autocast():
                    loss = self.raw(x.to(self.device), y.to(self.device))[1]
                totals[0] += loss.double() * len(x)
                totals[1] += len(x)
            reduce(totals)
            return (totals[0] / totals[1]).item()
        finally:
            self.raw.train()

    def update(self) -> dict:
        """Consume a complete window, even across an epoch boundary."""
        t, p = self.c.training, self.p
        start = time.monotonic()
        self.beat.mark("TRAINING")
        self.fault.pause()
        self.opt.zero_grad(set_to_none=True)
        losses = []
        indices = []
        p.attempted += 1
        backward_seconds = 0.0
        preflight_seconds = 0.0
        for micro in range(t.accumulation):
            x, y, ids = next(self.batches)
            indices.extend(ids.tolist())
            p.microbatches += 1
            p.samples += len(x) * self.c.distributed.world_size
            p.tokens += x.numel() * self.c.distributed.world_size
            sync = self.world == 1 or micro == t.accumulation - 1
            with nullcontext() if sync else self.model.no_sync():
                with self.autocast():
                    loss = self.model(x, y)[1]
                loss = self.fault.loss(loss)
                self.beat.mark("COMMUNICATING")
                preflight = time.monotonic()
                if reduce((~torch.isfinite(loss)).int()).item():
                    self.detector.decide(
                        "Nonfinite loss before backward", self.c.anomaly.invalid_action
                    )
                backward = time.monotonic()
                preflight_seconds += backward - preflight
                self.scaler.scale(loss / t.accumulation).backward()
            backward_seconds += time.monotonic() - backward
            losses.append(loss.detach())
        self.fault.gradients()
        # DDP has synchronized the complete window. Reject local post-sync
        # corruption on every peer before any rank applies an optimizer step.
        self.scaler.unscale_(self.opt)
        norm = torch.nn.utils.clip_grad_norm_(self.raw.parameters(), self.c.optimizer.clip)
        scale = self.scaler.get_scale()
        lr = self.opt.param_groups[0]["lr"]
        # Share both the safety flag and the value used by the threshold policy.
        flags = reduce(
            torch.stack([(~torch.isfinite(norm)).float(), norm.float()]), dist.ReduceOp.MAX
        )
        invalid, norm_value = flags.tolist()
        loss_value = reduce(torch.stack(losses).mean()).item() / self.world
        if invalid:
            # No rank may step. Explicitly back off even if only one rank saw Inf.
            if self.scaler.is_enabled():
                self.scaler.update(new_scale=scale * self.scaler.get_backoff_factor())
                # Explicit new_scale bypasses GradScaler's automatic reset.
                # A prior run of good steps must not immediately regrow the scale.
                state = self.scaler.state_dict()
                state["_growth_tracker"] = 0
                self.scaler.load_state_dict(state)
                self.detector.overflow()
                raise SkipUpdate("Overflow")
            self.detector.decide("Nonfinite gradient", self.c.anomaly.invalid_action)
        try:
            self.detector.observe(loss_value, norm_value, p.global_step)
        except SkipUpdate:
            if self.scaler.is_enabled():
                self.scaler.update(new_scale=scale)
            raise
        self.scaler.step(self.opt)
        self.scaler.update()
        if self.scaler.get_scale() < scale:
            self.detector.overflow()
            raise SkipUpdate("Overflow")
        self.scheduler.step()
        p.successful += 1
        p.global_step += 1
        self.log.step = p.global_step
        self.beat.mark("TRAINING", completed=True)
        p.last_loss = loss_value
        duration = time.monotonic() - start
        extremes = [duration, -duration]
        if self.world > 1:
            extremes = reduce(
                torch.tensor(extremes, device=self.device), dist.ReduceOp.MAX
            ).tolist()
        if extremes[0] > self.c.anomaly.latency:
            self.log.event("STEP_LATENCY", "Slow training step", "WARNING", seconds=extremes[0])
        return dict(
            self.log.base(),
            **{k: v for k, v in asdict(p).items() if k != "global_step"},
            simulated_delay_seconds=self.fault.delay,
            worker_state=self.beat.state,
            heartbeat_age=time.monotonic() - self.beat.sent,
            backward_host_seconds=backward_seconds,
            preflight_seconds=preflight_seconds,
            max_step_seconds=extremes[0],
            imbalance_seconds=sum(extremes),
            world_size=self.world,
            sample_ids=indices,
            loss=p.last_loss,
            lr=lr,
            gradient_norm=norm_value,
            scale=scale,
            skipped=p.attempted - p.successful,
            step_seconds=duration,
            samples_per_second=self.c.global_batch / duration,
            tokens_per_second=self.c.global_batch * self.c.model.context / duration,
        )

    def run(self) -> None:
        """Release loader processes and optional telemetry even on worker failure."""
        try:
            self._train()
        finally:
            self.batches.close()
            self.gpu.close()

    def _train(self) -> None:
        """Validate and persist metrics only on completed boundaries."""
        t = self.c.training
        self.beat.mark("RESTORING_CHECKPOINT")
        self.recovery.begin()
        parameters = sum(p.numel() for p in self.raw.parameters())
        self.log.event(
            "TRAINING_STARTED",
            f"parameters={parameters} effective_global_batch_size={self.c.global_batch}",
            parameters=parameters,
            effective_global_batch_size=self.c.global_batch,
        )
        while self.p.global_step < t.max_steps:
            if self.fault.boundary():
                self.log.event("STOPPED")
                return
            try:
                row = self.update()
            except SkipUpdate as exc:
                self.opt.zero_grad(set_to_none=True)
                self.log.event("UPDATE_SKIPPED", str(exc), attempted=self.p.attempted)
                continue
            step = self.p.global_step
            improved = False
            self.recovery.complete()
            row.update(self.gpu.sample(step % self.c.observability.log_every == 0))
            if step % t.validate_every == 0 or step == t.max_steps:
                self.beat.mark("VALIDATING")
                val = self.validate()
                if not math.isfinite(val):
                    self.detector.decide("Invalid validation loss", "restart")
                improved = self.p.best is None or val < self.p.best
                self.p.best = min(self.p.best if self.p.best is not None else math.inf, val)
                row["best"] = self.p.best
                row.update(validation_loss=val, perplexity=math.exp(min(val, 700)))
                self.log.event("VALIDATION_COMPLETED", loss=val)
            append(self.root / "metrics" / f"{self.log.name}.jsonl", row)
            if self.c.checkpointing.enabled and (
                improved or step % self.c.checkpointing.interval == 0 or step == t.max_steps
            ):
                self.beat.mark("CHECKPOINTING")
                self.checkpoints.save(improved, step == t.max_steps)
            if step % self.c.observability.log_every == 0 or step == t.max_steps:
                self.log.event("TRAINING_STEP_COMPLETED", f"loss={self.p.last_loss:.4f}")
