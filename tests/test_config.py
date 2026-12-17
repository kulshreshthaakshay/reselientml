from pathlib import Path

import pytest

from resilientml.config import load
from resilientml.records import Recorder, layout, read, rows, write


def test_profiles():
    for p in Path("configs").glob("*.yaml"):
        assert load(p).global_batch > 0
    for bad in [
        "model.dim=17",
        "distributed.world_size=0",
        "checkpointing.interval=0",
        "training.accumulation=-1",
        "recovery.max_restarts=.inf",
        "training.seed=true",
    ]:
        with pytest.raises(ValueError):
            load("configs/standard.yaml", [bad])


def test_records(tmp_path):
    root = tmp_path / "job"
    layout(root)
    write(root / "status.json", {"ok": True})
    assert read(root / "status.json")["ok"]
    Recorder(root).event("JOB_STARTED")
    row = rows(root / "events/supervisor.jsonl")[0]
    assert row["experiment_id"] == "job" and row["event_id"] and row["schema_version"] == 1


@pytest.mark.parametrize(
    "capabilities,world_size,unsupported",
    [
        ([(7, 5)], 1, [0]),
        ([(7, 5), (7, 5)], 2, [0, 1]),
        ([(8, 9), (7, 5)], 2, [1]),
        ([(7, 5), (8, 0)], 2, [0]),
        ([(8, 0), (9, 0)], 2, []),
        ([(8, 0), (7, 5)], 1, []),
    ],
)
def test_native_bf16_validation(monkeypatch, capabilities, world_size, unsupported):
    """Emulated support must never qualify a participating device for native BF16."""
    import torch

    from resilientml.config import devices_without_native_bf16

    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(capabilities))
    monkeypatch.setattr(torch.cuda, "get_device_capability", capabilities.__getitem__)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: True)
    assert devices_without_native_bf16(world_size) == unsupported
    overrides = ["distributed.device=cuda", f"distributed.world_size={world_size}"]
    if unsupported:
        with pytest.raises(ValueError, match="BF16 requires native GPU support") as error:
            load("configs/quick.yaml", [*overrides, "training.precision=bf16"])
        assert f"indices: {unsupported}" in str(error.value)
    else:
        assert (
            load("configs/quick.yaml", [*overrides, "training.precision=bf16"]).training.precision
            == "bf16"
        )
    for precision in ("fp16", "fp32"):
        config = load("configs/quick.yaml", [*overrides, f"training.precision={precision}"])
        assert config.training.precision == precision
        assert config.distributed.backend == "nccl"
