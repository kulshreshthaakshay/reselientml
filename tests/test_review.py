"""Regression tests for failure windows and real CUDA continuation."""

import sys
from types import SimpleNamespace

import pytest
import torch
from test_supervisor import profile
from test_training import small

from resilientml.checkpointing.manager import decode, verified
from resilientml.config import devices_without_native_bf16
from resilientml.data.corpus import corpus
from resilientml.models.transformer import GPT
from resilientml.observability.gpu import GPUMonitor
from resilientml.orchestration.commands import Inbox, submit
from resilientml.orchestration.control import get_events, get_metrics
from resilientml.orchestration.supervisor import TrainingSupervisor
from resilientml.records import Recorder, rows, write


@pytest.mark.parametrize("size", [1, 4096, 5000, 8192])
def test_partial_log(tmp_path, size):
    root = tmp_path / "job"
    small(root)
    Recorder(root, 0).event("WORKER_STARTED")
    with (root / "events/rank_0.jsonl").open("ab") as f:
        f.write(b"x" * size)
    Recorder(root, 0, 1).event("WORKER_STARTED")
    assert [e["generation"] for e in rows(root / "events/rank_0.jsonl")] == [0, 1]


def test_stop_after_claim(tmp_path):
    root = tmp_path / "job"
    cfg = small(root)
    uid = submit(root, cfg, {"type": "stop"})

    def poll(gen):
        return Inbox(Recorder(root, 0, gen), cfg, torch.device("cpu")).poll()

    assert poll(0)["id"] == uid
    assert poll(1)["id"] == uid
    write(root / "metadata.json", {"offset": 2})
    assert poll(2) is None


def test_generation_mode(tmp_path):
    cfg = small(tmp_path / "job")
    model = GPT(cfg.model, 3)
    x = torch.ones((1, 1), dtype=torch.long)
    model.generate(x, 1)
    assert model.training
    with pytest.raises(ValueError):
        model.generate(x, 1, float("nan"))


def test_custom_corpus_missing(tmp_path):
    root = tmp_path / "job"
    cfg = small(root)
    cfg.dataset.path = str(root / "missing.txt")
    with pytest.raises(FileNotFoundError):
        corpus(cfg, root)


def test_nvml_cleanup(monkeypatch):
    calls = []
    nv = SimpleNamespace(
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        NVMLError=RuntimeError,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="missing")
    )
    monitor = GPUMonitor(True)
    monitor._connect()
    monitor.close()
    monitor.close()
    assert calls == ["init", "shutdown"]


def test_resume_guard(tmp_path, monkeypatch):
    cfg = profile(tmp_path, monkeypatch, "runtime.timeout=0.001")
    first = TrainingSupervisor(cfg)
    assert first.run()["state"] == "TIMED_OUT"
    saved = (first.root / "summary.json").read_bytes()
    cfg.training.seed += 1
    with pytest.raises(ValueError, match="original"):
        TrainingSupervisor(cfg, first.root.name).run()
    assert (first.root / "summary.json").read_bytes() == saved


@pytest.mark.gpu
def test_cuda_overflow_restart(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    c = profile(
        tmp_path,
        monkeypatch,
        "distributed.device=cuda",
        "training.precision=fp16",
        "training.accumulation=2",
    )
    c.faults = [
        {"type": "inf_gradient", "trigger_step": 1},
        {"type": "nan_loss", "trigger_step": 3},
    ]
    supervisor = TrainingSupervisor(c)
    result = supervisor.run()
    assert result["state"] == "COMPLETED" and result["successful_recoveries"] == 1
    root = supervisor.root
    events = get_events(root.name)
    assert any(e["event_type"] == "AMP_OVERFLOW" for e in events)
    assert [e["global_step"] for e in events if e["event_type"] == "CHECKPOINT_RESTORED"] == [2]
    metrics = get_metrics(root.name)
    assert metrics[-1]["skipped"] == 1 and metrics[-1]["successful"] == 8
    assert metrics[1]["scale"] == metrics[0]["scale"] / 2
    assert metrics[1]["lr"] == c.optimizer.lr
    from resilientml.orchestration.control import list_checkpoints

    directory = root / "checkpoints"
    state = decode(verified(directory, list_checkpoints(root.name)[0]))
    assert state["scaler"]["_growth_tracker"] == 7
    assert state["ranks"][0]["cuda"] is not None and state["scheduler"]["last_epoch"] == 8


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_cuda_precision(tmp_path, monkeypatch, precision):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    if precision == "bf16" and devices_without_native_bf16(1):
        pytest.skip("CUDA device 0 lacks native BF16 support (requires compute capability >= 8.0)")
    c = profile(tmp_path, monkeypatch, "distributed.device=cuda", f"training.precision={precision}")
    result = TrainingSupervisor(c).run()
    assert result["state"] == "COMPLETED" and result["last_step"] == 8


def test_invalid_manifest(tmp_path):
    from resilientml.training.trainer import Trainer

    root = tmp_path / "version"
    manager = Trainer(small(root), root).checkpoints
    write(manager.manifest, {"version": 99, "checkpoints": []})
    with pytest.raises(ValueError, match="manifest"):
        manager.restore()
    write(manager.manifest, {"version": 1, "checkpoints": [{"committed": False}]})
    assert manager.restore() is None


def test_plan_isolation(tmp_path, monkeypatch):
    from resilientml.benchmarking.runner import scenario

    c = profile(tmp_path, monkeypatch, "anomaly.invalid_action=skip")
    assert scenario(c, "nan_loss").anomaly.invalid_action == "restart"
    assert c.anomaly.invalid_action == "skip"
    c.recovery.max_restarts = 0
    with pytest.raises(ValueError, match="budget"):
        scenario(c, "worker_crash")
