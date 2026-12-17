"""Command line for training, experiments and local control."""

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from resilientml.config import FAULTS, load
from resilientml.orchestration import control
from resilientml.records import read


def parser() -> argparse.ArgumentParser:
    """Build the public command surface."""
    p = argparse.ArgumentParser(prog="resilientml")
    sub = p.add_subparsers(dest="action", required=True)
    for action in ["train", "calibrate", "benchmark"]:
        cmd = sub.add_parser(action)
        cmd.add_argument("--config", required=True, type=Path)
        cmd.add_argument("--device", choices=["cpu", "cuda", "auto"])
        cmd.add_argument("--world-size", type=int)
        cmd.add_argument(
            "--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE"
        )
        if action == "train":
            cmd.add_argument("--faults", type=Path)
        if action == "calibrate":
            cmd.add_argument("--target-seconds", type=float, required=True)
        if action == "benchmark":
            cmd.add_argument("--scenario", default="all")
    for action in [
        "resume",
        "status",
        "workers",
        "events",
        "metrics",
        "checkpoints",
        "summary",
        "fault",
        "checkpoint",
        "stop",
    ]:
        cmd = sub.add_parser(action)
        cmd.add_argument("--job-id", required=True)
        if action == "events":
            cmd.add_argument("--follow", action="store_true")
        if action == "fault":
            cmd.add_argument("--type", required=True, choices=FAULTS)
            cmd.add_argument("--rank", type=int, default=0)
            cmd.add_argument("--duration", type=float, default=5)
            cmd.add_argument("--trigger-step", type=int, default=0)
            cmd.add_argument("--command-id")
    cmd = sub.add_parser("generate")
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--prompt", required=True)
    cmd.add_argument("--max-new-tokens", type=int, default=100)
    cmd.add_argument("--temperature", type=float, default=1.0)
    cmd.add_argument("--top-k", type=int)
    return p


def generate(args) -> str:
    """Load a retained, verified checkpoint from this workspace."""
    import torch

    from resilientml.checkpointing.manager import decode, verified
    from resilientml.data.corpus import Vocabulary
    from resilientml.models.transformer import GPT, Model

    path = args.checkpoint
    root = control.job(path.parent.parent.name)
    if path.absolute().parent != (root / "checkpoints").absolute():
        raise ValueError("Select a trusted local run checkpoint")
    entry = next((e for e in control.list_checkpoints(root.name) if e["path"] == path.name), None)
    if entry is None:
        raise ValueError("Checkpoint is not in manifest")
    s = decode(verified(root / "checkpoints", entry))
    vocab = Vocabulary(**s["tokenizer"])
    m = GPT(Model(**s["config"]["model"]), len(vocab.chars))
    m.load_state_dict(s["model"])
    tokens = m.generate(
        torch.tensor([vocab.encode(args.prompt)]), args.max_new_tokens, args.temperature, args.top_k
    )
    return vocab.decode(tokens[0].tolist())


def execute(a):
    """Dispatch without loading torch for read-only control commands."""
    action = a.action
    if action == "generate":
        return generate(a)
    if action in ("train", "calibrate", "benchmark"):
        if a.device:
            a.overrides.append("distributed.device=" + a.device)
        if a.world_size is not None:
            a.overrides.append(f"distributed.world_size={a.world_size}")
        c = load(a.config, a.overrides, hardware=False)
        if action == "train" and a.faults:
            c.faults = yaml.safe_load(a.faults.read_text())["faults"]
        if action == "train":
            return control.launch_job(c)
        from resilientml.benchmarking.runner import benchmark, calibrate

        return calibrate(c, a.target_seconds) if action == "calibrate" else benchmark(c, a.scenario)
    uid = a.job_id
    if action == "resume":
        from resilientml.orchestration.supervisor import TrainingSupervisor

        return TrainingSupervisor(load(control.job(uid) / "config.yaml", hardware=False), uid).run()
    if action == "summary":
        return read(control.job(uid) / "summary.json")
    if action == "fault":
        return control.inject_fault(
            uid,
            {
                "type": a.type,
                "rank": a.rank,
                "duration_seconds": a.duration,
                "trigger_step": a.trigger_step,
            },
            a.command_id,
        )
    if action == "events" and a.follow:
        seen = set()
        while True:
            finished = control.get_job_status(uid)["state"] in control.TERMINAL
            for e in control.get_events(uid):
                if e["event_id"] not in seen:
                    print(json.dumps(e), flush=True)
                seen.add(e["event_id"])
            if finished:
                return
            time.sleep(0.5)
    return {
        "status": control.get_job_status,
        "workers": control.list_workers,
        "events": control.get_events,
        "metrics": control.get_metrics,
        "checkpoints": control.list_checkpoints,
        "checkpoint": control.request_checkpoint,
        "stop": control.stop_job,
    }[action](uid)


def main() -> int:
    """Return nonzero for failed jobs, deadlines and cancellation."""
    try:
        a = parser().parse_args()
        result = execute(a)
        if result is not None:
            print(result if isinstance(result, str) else json.dumps(result, indent=2))
        if a.action in ("train", "resume"):
            return {"COMPLETED": 0, "FAILED": 1, "TIMED_OUT": 124, "CANCELLED": 130}[
                result["state"]
            ]
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
