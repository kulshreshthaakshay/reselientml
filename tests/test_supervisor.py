import threading
import time
from pathlib import Path

import pytest

from resilientml.config import load
from resilientml.orchestration import control
from resilientml.orchestration.supervisor import TrainingSupervisor


def profile(tmp_path, monkeypatch, *args):
    c = load(Path(__file__).resolve().parents[1] / "configs/cpu_smoke.yaml", list(args))
    monkeypatch.chdir(tmp_path)
    c.dataset.path = str(tmp_path / "text.txt")
    Path(c.dataset.path).write_text("abc def " * 400)
    return c


@pytest.mark.parametrize(
    "kind,state",
    [
        ("checkpoint_corruption", "COMPLETED"),
        ("checkpoint_interruption", "COMPLETED"),
        ("worker_crash", "FAILED"),
        ("hang", "COMPLETED"),
    ],
)
def test_failure(tmp_path, monkeypatch, kind, state):
    c = profile(tmp_path, monkeypatch)
    if kind == "worker_crash":
        c.recovery.max_restarts = 0
    c.faults = [{"type": kind, "trigger_step": 5, "duration_seconds": 5}]
    c.observability.heartbeat = 0.1
    c.observability.stale = 1.5
    supervisor = TrainingSupervisor(c)
    s = supervisor.run()
    assert s["state"] == state
    with pytest.raises(RuntimeError):
        supervisor.transition("TRAINING")
    events = control.get_events(s["experiment_id"])
    assert sum(e["event_type"] == "FAULT_INJECTED" for e in events) == 1
    if kind == "hang":
        assert any(e["event_type"] == "WORKER_HEARTBEAT_MISSED" for e in events)
    if state == "COMPLETED":
        assert any(
            e["event_type"] == "CHECKPOINT_RESTORED"
            and e["global_step"] == (2 if kind == "checkpoint_corruption" else 4)
            for e in events
        )
    for e in events:
        if e["event_type"] == "WORKER_STARTED":
            assert not Path(f"/proc/{e['metadata']['pid']}").exists()


def test_timeout(tmp_path, monkeypatch):
    c = profile(tmp_path, monkeypatch, "runtime.timeout=0.5")
    assert control.launch_job(c)["state"] == "TIMED_OUT"


def test_manual(tmp_path, monkeypatch):
    c = profile(tmp_path, monkeypatch, "training.max_steps=100")
    supervisor = TrainingSupervisor(c)
    root = supervisor.root

    def request():
        deadline = time.monotonic() + 35
        while not (root / "heartbeats/rank_0.json").exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        control.request_checkpoint(root.name)
        while not control.list_checkpoints(root.name):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        control.stop_job(root.name)

    thread = threading.Thread(target=request, daemon=True)
    thread.start()
    assert supervisor.run()["state"] == "CANCELLED"
    thread.join(2)
    assert len(list((root / "commands/completed").glob("*.json"))) == 2
    assert control.list_checkpoints(root.name)[0]["final"]
    restored = TrainingSupervisor(c, root.name).run()
    assert restored["state"] == "COMPLETED" and restored["last_step"] == 100
    assert restored["generation"] == 1


@pytest.mark.gpu
@pytest.mark.parametrize("count", [1, 2])
def test_cuda(tmp_path, monkeypatch, count):
    import torch

    if torch.cuda.device_count() < count:
        pytest.skip(f"Requires at least {count} CUDA device(s)")
    c = profile(
        tmp_path,
        monkeypatch,
        "distributed.device=cuda",
        f"distributed.world_size={count}",
        "training.precision=fp16",
    )
    if count == 2:
        c.faults = [
            {"type": "worker_crash", "rank": 1, "trigger_step": 3},
            {"type": "nan_loss", "rank": 0, "trigger_step": 5},
        ]
    result = control.launch_job(c)
    assert result["state"] == "COMPLETED"
    assert result["successful_recoveries"] == (2 if count == 2 else 0)
    assert control.get_metrics(result["experiment_id"])[-1]["peak_allocated_bytes"] > 0


def test_two_restarts(tmp_path, monkeypatch):
    c = profile(tmp_path, monkeypatch, "distributed.world_size=2", "training.max_steps=12")
    c.faults = [
        {"type": "checkpoint", "trigger_step": 1},
        {"type": "worker_crash", "rank": 1, "trigger_step": 3},
        {"type": "nan_loss", "rank": 0, "trigger_step": 5},
        {"type": "straggler", "rank": 1, "trigger_step": 7, "duration_seconds": 0.15},
    ]
    result = control.launch_job(c)
    assert result["state"] == "COMPLETED" and result["injected_faults"] == 3
    assert result["successful_recoveries"] == 2 and result["recomputed_steps"] == 2
    assert result["peak_step_seconds"] >= 0.14
    root = control.job(result["experiment_id"])
    assert (root / "metrics/aggregated.csv").stat().st_size > 0
    assert len(list((root / "commands/completed").glob("*.json"))) == 4
    for rank in range(2):
        events = [e for e in control.get_events(root.name) if e["rank"] == rank]
        assert [e["global_step"] for e in events if e["event_type"] == "CHECKPOINT_RESTORED"] == [
            2,
            4,
        ]
        assert sum(e["event_type"] == "ANOMALY_DETECTED" for e in events) == 1


def test_live_deadline(tmp_path, monkeypatch):
    c = profile(tmp_path, monkeypatch, "distributed.world_size=2", "runtime.timeout=9")
    c.faults = [{"type": "hang", "rank": 1, "trigger_step": 2, "duration_seconds": 25}]
    s = control.launch_job(c)
    assert s["state"] == "TIMED_OUT" and s["injected_faults"] == 1
    starts = [
        e for e in control.get_events(s["experiment_id"]) if e["event_type"] == "WORKER_STARTED"
    ]
    assert len(starts) == 2
    for e in starts:
        assert not Path(f"/proc/{e['metadata']['pid']}").exists()
