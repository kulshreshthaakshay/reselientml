"""Single-node torchrun environment and collective helpers."""

import os
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist

from resilientml.config import Config
from resilientml.records import Recorder


def ranks(value: object) -> list:
    """Collect small, trusted local rank metadata in rank order."""
    if not dist.is_initialized():
        return [value]
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """In-place reduction with a local fast path."""
    if dist.is_initialized():
        dist.all_reduce(tensor, op)
    return tensor


@contextmanager
def group(c: Config, log: Recorder):
    """Bind one local GPU per rank before initializing NCCL."""
    env = {
        k: os.environ[k]
        for k in [
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "TORCHELASTIC_RESTART_COUNT",
            "TORCHELASTIC_RUN_ID",
        ]
    }
    local = int(env["LOCAL_RANK"])
    d = c.distributed
    if (
        int(env["WORLD_SIZE"]) != d.world_size
        or int(env["LOCAL_WORLD_SIZE"]) != d.world_size
        or local != log.rank
    ):
        raise RuntimeError("Expected fixed single-node topology")
    if d.device == "cuda":
        if d.world_size > torch.cuda.device_count():
            raise RuntimeError("Insufficient GPUs")
        torch.cuda.set_device(local)
    if d.world_size > 1:
        # The agent may keep a store across restarts. Never reuse peer addresses.
        timeout = timedelta(seconds=d.timeout)
        store, rank, world = next(dist.rendezvous("env://", timeout=timeout))
        namespace = dist.PrefixStore(f"{log.root.name}/{log.generation}", store)
        dist.init_process_group(
            d.backend, store=namespace, rank=rank, world_size=world, timeout=timeout
        )
    try:
        log.event("PROCESS_GROUP_INITIALIZED", backend=d.backend, environment=env)
        yield
    finally:
        # A failed peer may never reach a barrier.
        if dist.is_initialized():
            dist.destroy_process_group()
