import pytest
import torch

from resilientml.config import load
from resilientml.records import layout, rows
from resilientml.training.trainer import Trainer, factor


def small(root):
    layout(root)
    c = load("configs/cpu_smoke.yaml")
    path = root / "input.txt"
    path.write_text("abc " * 200)
    c.dataset.path = str(path)
    return c


def test_learning(tmp_path):
    c = small(tmp_path / "train")
    c.training.max_steps = 25
    c.optimizer.lr = 0.005
    trainer = Trainer(c, tmp_path / "train")
    trainer.run()
    metrics = rows(tmp_path / "train/metrics/rank_0.jsonl")
    assert metrics[-1]["loss"] < metrics[0]["loss"] / 2
    assert trainer.raw.training and trainer.p.epoch > 0
    assert [factor(i, 2, 4) for i in range(5)] == [0.5, 1, 1, 0.5, 0]


def equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    else:
        assert a == b


def test_exact(tmp_path):
    root = tmp_path / "exact"
    c = small(root)
    c.training.accumulation = 2
    a = Trainer(c, root)
    for _ in range(4):
        a.update()
    a.checkpoints.save()
    expected = [a.update()["sample_ids"] for _ in range(5)]
    b = Trainer(c, root)
    assert b.checkpoints.restore() == 4
    assert expected == [b.update()["sample_ids"] for _ in range(5)]
    assert a.p == b.p
    for key in ["raw", "opt", "scheduler", "scaler"]:
        equal(getattr(a, key).state_dict(), getattr(b, key).state_dict())
    c.training.seed += 1
    with pytest.raises(ValueError, match="Incompatible"):
        Trainer(c, root).checkpoints.restore()


def test_retention(tmp_path):
    root = tmp_path / "keep"
    c = small(root)
    trainer = Trainer(c, root)
    manager = trainer.checkpoints
    for i in range(6):
        trainer.update()
        manager.save(best=i == 0, final=i == 5)
    assert [e["step"] for e in manager.entries()] == [6, 5, 4, 1]

    def crash():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        manager.save(interrupt=crash)
    assert manager.restore() == 6
    (manager.directory / manager.entries()[0]["path"]).write_bytes(b"invalid")
    assert manager.restore() == 5


def test_missing(tmp_path):
    root = tmp_path / "missing"
    t = Trainer(small(root), root)
    t.log.generation = 1
    with pytest.raises(RuntimeError, match="No valid"):
        t.recovery.begin()
    t.c.recovery.missing = "initial"
    t.recovery.begin()
    assert t.p.global_step == 0


def test_anomaly(tmp_path):
    from resilientml.reliability.heartbeat import stale_reason

    root = tmp_path / "monitor"
    t = Trainer(small(root), root)
    for i in range(22):
        t.detector.observe(1.0, 1.0, i)
    for i in range(3):
        t.detector.observe(5.0, 1.0, 22 + i)
    assert rows(root / "events/rank_0.jsonl")[-1]["message"] == "Persistent loss spikes"
    row = {"state": "COMMUNICATING", "progress_time": 0, "monotonic": 15}
    assert not stale_reason(row, 16, 5, 20)
    assert stale_reason(row, 21, 5, 20)


def test_duplicate(tmp_path):
    from resilientml.orchestration.commands import submit

    root = tmp_path / "cmd"
    t = Trainer(small(root), root)
    spec = {"type": "checkpoint"}
    with pytest.raises(ValueError):
        submit(root, t.c, dict(spec, pid=123))
    key = submit(root, t.c, spec)
    t.fault.boundary()
    submit(root, t.c, spec, key)
    assert not t.fault.inbox.poll() and t.checkpoints.entries()[0]["step"] == 0


def test_bad_snapshot(tmp_path):
    root = tmp_path / "invalid"
    trainer = Trainer(small(root), root)
    trainer.update()
    trainer.checkpoints.save()
    with torch.no_grad():
        next(trainer.raw.parameters()).fill_(torch.inf)
    with pytest.raises(FloatingPointError):
        trainer.checkpoints.save()
    assert len(trainer.checkpoints.entries()) == 1
    assert trainer.checkpoints.restore() == 1


def test_prefetch(tmp_path):
    root = tmp_path / "prefetch"
    c = small(root)
    c.dataset.workers = 1
    trainer = Trainer(c, root)
    trainer.update()
    trainer.checkpoints.save()
    expected = trainer.update()
    trainer.checkpoints.restore()
    actual = trainer.update()
    assert expected["sample_ids"] == actual["sample_ids"] and expected["loss"] == actual["loss"]
