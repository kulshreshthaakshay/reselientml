"""Paired real training trials and lightweight SVG reporting."""

import math
import statistics as stats
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from resilientml.config import Config, dump, load
from resilientml.observability.metrics import table
from resilientml.orchestration.control import get_events, job, launch_job
from resilientml.records import atomic, rows, write

SCENARIOS = (
    "baseline",
    "checkpoint",
    "no_recovery",
    "worker_crash",
    "nan_loss",
    "straggler",
    "checkpoint_corruption",
    "checkpoint_interruption",
)


def calibrate(c: Config, target: float) -> dict:
    """Measure steady-state update latency and write a new profile for review."""
    if not math.isfinite(target) or target <= 0:
        raise ValueError("Expected a positive target")
    c = deepcopy(c)
    c.validate()
    trial = deepcopy(c)
    b = c.benchmarking
    trial.training.max_steps = b.warmup + b.measure
    trial.checkpointing.enabled = False
    trial.faults = []
    result = launch_job(trial)
    if result["state"] != "COMPLETED":
        raise RuntimeError(str(result))
    root = job(result["experiment_id"])
    samples = rows(root / "metrics/rank_0.jsonl")[b.warmup :]
    seconds = stats.mean(m["max_step_seconds"] for m in samples)
    profile = deepcopy(c)
    profile.dataset = load(root / "config.yaml", hardware=False).dataset
    profile.training.max_steps = max(1, int(target / seconds))
    profile.validate()
    path = root / "calibrated.yaml"
    atomic(path, dump(profile).encode())
    info = {
        "target_seconds": target,
        "seconds_per_step": seconds,
        "samples": len(samples),
        "steps": profile.training.max_steps,
        "config": str(path),
    }
    write(root / "calibration.json", info)
    return info


def statistics(samples: list[float]) -> dict:
    """Report sample deviation and percentiles only with sufficient data."""
    summary = {
        "n": len(samples),
        "mean": stats.mean(samples),
        "median": stats.median(samples),
        "minimum": min(samples),
        "maximum": max(samples),
        "stdev": stats.stdev(samples) if len(samples) > 1 else None,
    }
    if len(samples) >= 20:
        summary["p95"] = stats.quantiles(samples, n=20, method="inclusive")[-1]
    return summary


def plot(path: Path, results: list) -> None:
    """One horizontal bar per measured trial."""
    maximum = max(r["seconds"] for r in results)
    with path.open("w") as out:
        print(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="780" height="{55 + len(results) * 30}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="14"><text x="12" y="22">Job wall time (seconds, includes startup and recovery)</text>',
            file=out,
        )
        for i, row in enumerate(results):
            y = 40 + i * 30
            width = 400 * row["seconds"] / maximum
            color = "#247874" if row["state"] == "COMPLETED" else "#b85432"
            print(
                f'<text x="12" y="{y + 14}">{row["scenario"]} #{row["trial"]}</text><rect x="230" y="{y}" width="{width}" height="18" fill="{color}"/><text x="{240 + width}" y="{y + 14}">{row["seconds"]:.3f} s</text>',
                file=out,
            )
        print("</g></svg>", file=out)


def scenario(c: Config, name: str) -> Config:
    """Preserve workload while varying only failure and checkpoint policies."""
    cfg = deepcopy(c)
    b = cfg.benchmarking
    cfg.checkpointing.enabled = name not in ("single", "baseline")
    cfg.faults = []
    if name == "single":
        cfg.training.batch_size *= cfg.distributed.world_size
        cfg.distributed.world_size = 1
    if name == "nan_loss":
        cfg.anomaly.invalid_action = "restart"
    if (
        name in ("worker_crash", "nan_loss", "checkpoint_corruption", "checkpoint_interruption")
        and not cfg.recovery.max_restarts
    ):
        raise ValueError(f"{name} requires a positive restart budget")
    if name == "no_recovery":
        cfg.recovery.max_restarts = 0
    if name in SCENARIOS[2:]:
        kind = "worker_crash" if name == "no_recovery" else name
        rank = 0 if kind.startswith("checkpoint") else cfg.distributed.world_size - 1
        if kind != "straggler" and b.trigger_step < cfg.checkpointing.interval:
            raise ValueError("Trigger after the first periodic checkpoint")
        if kind == "checkpoint_corruption" and (
            cfg.checkpointing.keep < 2 or b.trigger_step < 2 * cfg.checkpointing.interval
        ):
            raise ValueError("Corruption needs two retained checkpoints before trigger")
        cfg.faults = [
            {
                "type": kind,
                "rank": rank,
                "trigger_step": b.trigger_step,
                "duration_seconds": b.duration,
            }
        ]
    cfg.validate()
    return cfg


def benchmark(c: Config, selection: str) -> dict:
    """Write individual, aggregate and paired measurements under the first job."""
    c = deepcopy(c)
    c.validate()
    plans = {"all": SCENARIOS, "scaling": ("single", "baseline"), "overhead": SCENARIOS[:2]}
    names = plans.get(selection, (selection,))
    if selection not in plans and selection not in SCENARIOS:
        raise ValueError(f"Choose from {SCENARIOS}, overhead, scaling or all")
    if selection == "scaling" and c.distributed.world_size < 2:
        raise ValueError("Scaling requires multiple ranks")
    configs = {n: scenario(c, n) for n in names}
    results = []
    paired = []
    groups = defaultdict(list)
    for rep in range(1, c.benchmarking.repetitions + 1):
        times = {}
        for name, cfg in configs.items():
            s = launch_job(cfg)
            uid = s["experiment_id"]
            if not results:
                pinned = load(job(uid) / "config.yaml", hardware=False).dataset
                for plan in configs.values():
                    plan.dataset = deepcopy(pinned)
            seconds = s["runtime_seconds"]
            times[name] = seconds
            groups[name].append(seconds)
            row = {
                "trial": rep,
                "scenario": name,
                "job_id": uid,
                "state": s["state"],
                "seconds": seconds,
                "lost_steps": s["lost_steps"],
                "recoveries": s["successful_recoveries"],
                "checkpoint_seconds": s["checkpoint_seconds"],
                "peak_step_seconds": s["peak_step_seconds"],
                "tokens_per_second": s["training_tokens_per_second"],
            }
            results.append(row)
            first = job(results[0]["job_id"])
            table(first / "benchmarks/trials.csv", results)
            expected = "FAILED" if name == "no_recovery" else "COMPLETED"
            if s["state"] != expected or (name in SCENARIOS[2:] and s["injected_faults"] != 1):
                raise RuntimeError(f"Unexpected scenario outcome {s}")
            if (
                name
                in ("worker_crash", "nan_loss", "checkpoint_corruption", "checkpoint_interruption")
                and not s["successful_recoveries"]
            ):
                raise RuntimeError(f"Recovery missing for {uid}")
            if name == "checkpoint_corruption" and not any(
                e["event_type"] == "CHECKPOINT_CORRUPTED" for e in get_events(uid)
            ):
                raise RuntimeError("Missing fallback evidence")
        pair = {"trial": rep}
        if "baseline" in times and "checkpoint" in times:
            pair["overhead_percent"] = (
                100 * (times["checkpoint"] - times["baseline"]) / times["baseline"]
            )
        if "single" in times:
            pair["strong_speedup"] = times["single"] / times["baseline"]
            pair["efficiency"] = pair["strong_speedup"] / c.distributed.world_size
        if len(pair) > 1:
            paired.append(pair)
    summary = {name: statistics(times) for name, times in groups.items()}
    report = {"root": str(first), "runtimes": summary, "comparisons": paired, "trials": results}
    table(first / "benchmarks/statistics.csv", [dict(scenario=n, **s) for n, s in summary.items()])
    write(first / "benchmarks/report.json", report)
    plot(first / "plots/runtime.svg", results)
    return report
