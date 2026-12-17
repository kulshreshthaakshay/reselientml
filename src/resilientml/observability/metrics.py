"""Derive generation-aware summaries from durable records."""

import csv
from collections import Counter
from pathlib import Path

from resilientml.orchestration.control import timeline
from resilientml.records import rows


def table(path: Path, data: list[dict]) -> None:
    """Write union of fields, including optional telemetry."""
    if not data:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        writer.writeheader()
        writer.writerows(data)


def summarize(root: Path, offset: int) -> dict:
    """Use failure dispatch when known, otherwise the earliest observed failure."""
    all_metrics = rows(root / "metrics/rank_0.jsonl")
    table(root / "metrics/aggregated.csv", all_metrics)
    metrics = [m for m in all_metrics if m["generation"] >= offset]
    events = [e for e in timeline(root, "events") if e["generation"] >= offset]
    commits = [e["metadata"] for e in events if e["event_type"] == "CHECKPOINT_COMMITTED"]
    kinds = Counter(e["event_type"] for e in events)
    generations = sorted({e["generation"] for e in events if e["event_type"] == "WORKER_STARTED"})
    recoveries = []
    failures = []
    for gen in generations:
        current = [e for e in events if e["generation"] == gen]
        dispatch = next(
            (
                e
                for e in reversed(current)
                if e["event_type"] == "FAULT_INJECTED"
                and e["message"] != "straggler"
                and (
                    e["message"] != "inf_gradient"
                    or any(x["event_type"] == "WORKER_FAILED" for x in current)
                )
            ),
            None,
        )
        signals = [e for e in current if e["event_type"] == "WORKER_FAILED"]
        detection = next((e for e in signals if e["rank"] == -1), None)
        if not signals and gen == generations[-1]:
            continue
        signal = dispatch or next(iter(signals), None)
        if not signal:
            continue
        before = max(
            [signal["global_step"], *[m["global_step"] for m in metrics if m["generation"] == gen]]
        )
        failures.append(
            {
                "generation": gen,
                "step": before,
                "rank": signal["rank"]
                if signal["rank"] >= 0
                else signal["metadata"].get("affected_rank"),
                "detection_seconds": max(0, detection["elapsed"] - dispatch["elapsed"])
                if dispatch and detection
                else None,
            }
        )
        next_events = [e for e in events if e["generation"] == gen + 1 and e["rank"] == 0]
        restore = next((e for e in next_events if e["event_type"] == "CHECKPOINT_RESTORED"), None)
        success = next((e for e in next_events if e["event_type"] == "RECOVERY_COMPLETED"), None)
        started = next((e for e in next_events if e["event_type"] == "WORKER_STARTED"), None)
        if gen + 1 in generations:
            initialized = any(e["event_type"] == "RESTART_FROM_INITIAL" for e in next_events)
            step = restore["global_step"] if restore else (0 if initialized else None)
            recoveries.append(
                {
                    "generation": gen + 1,
                    "restored_step": step,
                    "success": bool(success),
                    "lost_steps": max(0, before - step) if step is not None else None,
                    "recomputed_steps": sum(
                        step is not None
                        and m["generation"] == gen + 1
                        and step < m["global_step"] <= before
                        for m in metrics
                    ),
                    "restart_seconds": started["elapsed"] - signal["elapsed"] if started else None,
                    "restore_seconds": restore["metadata"]["restore_seconds"] if restore else None,
                    "recovery_seconds": success["elapsed"] - signal["elapsed"] if success else None,
                }
            )
    successes = sum(r["success"] for r in recoveries)
    terminal_loss = 0
    if failures and failures[-1]["generation"] == generations[-1]:
        terminal_loss = max(0, failures[-1]["step"] - max([0, *[e["step"] for e in commits]]))
    return {
        "checkpoint_count": len(commits),
        "checkpoint_seconds": sum(e["commit_seconds"] for e in commits),
        "checkpoint_bytes": sum(e["size"] for e in commits),
        "injected_faults": kinds["FAULT_INJECTED"],
        "anomalies": sum(e["rank"] == 0 and e["event_type"] == "ANOMALY_DETECTED" for e in events),
        "rank_anomaly_reports": kinds["ANOMALY_DETECTED"],
        "worker_failures": len(failures),
        "failures": failures,
        "recovery_attempts": len(recoveries),
        "successful_recoveries": successes,
        "recovery_success_rate": successes / len(recoveries) if recoveries else None,
        "recoveries": recoveries,
        "lost_steps": sum(r["lost_steps"] or 0 for r in recoveries) + terminal_loss,
        "recomputed_steps": sum(r["recomputed_steps"] for r in recoveries),
        "last_step": metrics[-1]["global_step"] if metrics else None,
        "final_loss": metrics[-1]["loss"] if metrics else None,
        "peak_step_seconds": max((m["max_step_seconds"] for m in metrics), default=None),
        "training_tokens_per_second": sum(
            m["tokens_per_second"] * m["step_seconds"] for m in metrics
        )
        / sum(m["max_step_seconds"] for m in metrics)
        if metrics
        else None,
    }
