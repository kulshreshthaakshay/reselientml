import pytest
from test_supervisor import profile

from resilientml.benchmarking.runner import calibrate, scenario, statistics
from resilientml.config import load


def test_strong():
    c = load("configs/standard.yaml", ["distributed.device=cpu", "distributed.world_size=2"])
    assert scenario(c, "single").global_batch == scenario(c, "baseline").global_batch
    assert statistics([1, 2, 3])["stdev"] == 1
    assert statistics(list(range(1, 21)))["p95"] == pytest.approx(19.05)


def test_calibration(tmp_path, monkeypatch):
    c = profile(tmp_path, monkeypatch)
    result = calibrate(c, 300)
    assert result["samples"] == 6 and result["seconds_per_step"] > 0
    assert load(result["config"]).training.max_steps == result["steps"]
    assert c.training.max_steps == 8
