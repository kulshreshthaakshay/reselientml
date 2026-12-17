"""Bounded live CPU worker-group tests."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from resilientml.config import dump, load
from resilientml.records import layout, rows


def test_external_kill(tmp_path):
    root = tmp_path / "elastic"
    layout(root)
    c = load(
        "configs/cpu_smoke.yaml",
        [
            "distributed.world_size=2",
            "training.accumulation=2",
            "training.max_steps=24",
            "checkpointing.interval=4",
        ],
    )
    path = root / "input.txt"
    path.write_text("abcdef " * 400)
    c.dataset.path = str(path)
    (root / "config.yaml").write_text(dump(c))
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "--max-restarts=1",
            "--monitor-interval=.2",
            "-m",
            "resilientml.worker",
            str(root),
        ]
    )
    try:
        deadline = time.monotonic() + 45
        while not (root / "checkpoints/manifest.json").exists():
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(0.005)
        pid = rows(root / "events/rank_1.jsonl")[0]["metadata"]["pid"]
        os.kill(pid, signal.SIGKILL)
        assert proc.wait(timeout=60) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=40)
    for rank in range(2):
        events = rows(root / f"events/rank_{rank}.jsonl")
        assert any(
            e["event_type"] == "CHECKPOINT_RESTORED" and e["generation"] == 1 for e in events
        )
        assert events[-1]["global_step"] == 24
    a, b = [rows(root / f"metrics/rank_{i}.jsonl")[-1] for i in range(2)]
    assert a["loss"] == b["loss"] and a["gradient_norm"] == b["gradient_norm"]
    assert not set(a["sample_ids"]) & set(b["sample_ids"])
    assert a["validation_loss"] == b["validation_loss"] and a["microbatches"] == 48


def test_coordination(tmp_path):
    from resilientml.orchestration.commands import submit

    root = tmp_path / "anomaly"
    layout(root)
    c = load("configs/cpu_smoke.yaml", ["distributed.world_size=2", "anomaly.invalid_action=skip"])
    path = root / "input.txt"
    path.write_text("abcdef " * 400)
    c.dataset.path = str(path)
    (root / "config.yaml").write_text(dump(c))
    for i, kind in enumerate(("nan_loss", "inf_gradient", "straggler", "hang")):
        submit(root, c, {"type": kind, "trigger_step": i, "rank": 1, "duration_seconds": 0.05})
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m",
            "resilientml.worker",
            str(root),
        ],
        check=True,
        timeout=50,
    )
    for rank in range(2):
        metrics = rows(root / f"metrics/rank_{rank}.jsonl")
        assert len(metrics) == 8 and metrics[-1]["skipped"] == 2
        assert metrics[0]["lr"] == c.optimizer.lr / 2
        assert metrics[2]["step_seconds"] >= 0.045
        assert (
            sum(
                e["event_type"] == "ANOMALY_DETECTED"
                for e in rows(root / f"events/rank_{rank}.jsonl")
            )
            == 2
        )


def test_ddp_equivalence(tmp_path, monkeypatch):
    """Compare one averaged DDP update against the same eight windows locally."""
    import torch

    from resilientml.checkpointing.manager import decode, verified
    from resilientml.orchestration.control import job, launch_job, list_checkpoints
    from resilientml.training.trainer import Trainer

    c = load(
        "configs/cpu_smoke.yaml",
        [
            "distributed.world_size=2",
            "training.batch_size=2",
            "training.accumulation=2",
            "training.max_steps=1",
            "model.dropout=0",
        ],
    )
    monkeypatch.chdir(tmp_path)
    c.dataset.path = str(tmp_path / "corpus.txt")
    (tmp_path / "corpus.txt").write_text("abcdefghij " * 200)
    result = launch_job(c)
    assert result["state"] == "COMPLETED"
    uid = result["experiment_id"]
    saved = decode(verified(job(uid) / "checkpoints", list_checkpoints(uid)[0]))
    c.distributed.world_size = 1
    c.training.batch_size = 8
    c.training.accumulation = 1
    local = Trainer(c, tmp_path)
    row = local.update()
    assert sorted(row["sample_ids"]) == sorted(
        i
        for rank in range(2)
        for i in rows(job(uid) / f"metrics/rank_{rank}.jsonl")[0]["sample_ids"]
    )
    # FP32 reductions change summation order. Check averaged gradients through Adam's first moment.
    for key, state in local.opt.state_dict()["state"].items():
        torch.testing.assert_close(
            state["exp_avg"], saved["optimizer"]["state"][key]["exp_avg"], rtol=1e-5, atol=1e-7
        )
    assert abs(local.validate() - saved["ranks"][0]["progress"]["best"]) < 1e-5


def test_asymmetric_checkpoint_read(tmp_path):
    """One worker loses access to the newest payload, then to both."""
    from resilientml.orchestration.supervisor import terminate

    root = tmp_path / "fallback"
    layout(root)
    c = load("configs/cpu_smoke.yaml", ["distributed.world_size=2"])
    path = root / "input.txt"
    path.write_text("abcde " * 400)
    c.dataset.path = str(path)
    (root / "config.yaml").write_text(dump(c))
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(Path(__file__)),
            str(root),
        ]
    )
    try:
        assert proc.wait(timeout=60) == 0
    finally:
        terminate(proc)


if __name__ == "__main__":
    import shutil

    from resilientml.distributed.context import group
    from resilientml.records import Recorder
    from resilientml.training.trainer import Trainer

    root = Path(sys.argv[1])
    config = load(root / "config.yaml")
    log = Recorder(root, int(os.environ["RANK"]))
    with group(config, log):
        trainer = Trainer(config, root, log)
        manager = trainer.checkpoints
        for _ in range(2):
            trainer.update()
            manager.save()
        if log.rank == 1:
            partial = root / "partial"
            partial.mkdir()
            shutil.copy(manager.directory / manager.entries()[1]["path"], partial)
            manager.directory = partial
        assert manager.restore() == 1
        if log.rank == 1:
            manager.directory = root / "absent"
        assert manager.restore() is None
