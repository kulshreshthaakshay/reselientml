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
