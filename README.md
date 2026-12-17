# ResilientML

ResilientML trains a character-level decoder on Tiny Shakespeare and lets you break a running job. Kill a worker, corrupt a checkpoint or introduce a NaN. Follow the worker group through restart and measure how much training had to be repeated.

The model is small enough for CPU fault tests. The same engine supports a single CUDA device and one NCCL rank per GPU. See the [implementation report](IMPLEMENTATION_REPORT.md) for the measured CPU results and [engineering review](docs/engineering_review.md) for the local CUDA checks and remaining hardware limits.

```mermaid
flowchart TD
    CLI[CLI or Python caller] --> S[TrainingSupervisor]
    CLI --> Q[Durable command spool]
    S --> T[torchrun / TorchElastic]
    T --> A[Rank 0]
    T --> B[Rank 1 ... N]
    A <-->|DDP gradients and safety votes| B
    Q --> A
    A --> M[Immutable snapshots + manifest]
    M -->|restore| A
    M -->|restore| B
    A --> F[Heartbeats, metrics and events]
    B --> F
    F --> S
    F --> R[CSV, JSON and SVG reports]
```

## Install and run

Use Linux or Ubuntu under WSL2, Python 3.11+ and a local filesystem. Run commands from this repository in both terminals. A Linux filesystem is preferable to a Windows mount for metadata-heavy jobs.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CPU environment
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m resilientml train --config configs/cpu_smoke.yaml
bash scripts/run_cpu_demo.sh
```

For a GPU environment, install a CUDA-enabled PyTorch build compatible with the host driver, then install the project. On the verified WSL machine, activate the existing environment with `source ~/.venvs/resilientml/bin/activate`. For a fresh environment see the [tested installation](docs/engineering_review.md). The optional GPU extra adds NVML telemetry.

```bash
python -m pip install -e '.[dev,gpu]'
python -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
python -m resilientml train --config configs/quick.yaml --device cuda
python -m resilientml train --config configs/standard.yaml --device cuda --world-size 2
```

The CLI starts torchrun itself. Use a single invocation. A one-rank job uses one training process under the agent without DDP wrapping. See [Kaggle setup](docs/kaggle_setup.md) and the [notebook](notebooks/kaggle_quickstart.ipynb) to validate dual T4s.

The supervisor fetches the [1.1 MB corpus](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) once into `data-cache/input.txt`. For offline use place the original bytes there. For a custom UTF-8 corpus pass `--set dataset.path=/absolute/path/to/text.txt`. Only the default cache path supports automatic downloads. A missing custom file fails before worker launch. The digest and sorted vocabulary are recorded. Train and validation partitions use contiguous 90/10 splits before slicing context windows.

## Two-terminal recovery exercise

Start a job long enough to interact with. Adjust the step budget for your machine. The smoke profile finishes too quickly for most manual exercises.

```bash
# Terminal one
python -m resilientml train --config configs/quick.yaml --device cpu --world-size 2 \
  --set training.max_steps=2000 --set runtime.timeout=900
```

Copy the printed job ID. Run these commands individually in terminal two. Wait for a committed checkpoint before the first crash, then for RECOVERY_COMPLETED after each disruptive command. Watch terminal one or run the event follower and interrupt the follower with Ctrl-C.

```bash
export JOB=replace_with_job_id
python -m resilientml status --job-id "$JOB"
python -m resilientml workers --job-id "$JOB"
python -m resilientml checkpoint --job-id "$JOB"
python -m resilientml checkpoints --job-id "$JOB"
python -m resilientml fault --job-id "$JOB" --type worker_crash --rank 1
python -m resilientml fault --job-id "$JOB" --type nan_loss --rank 0
python -m resilientml fault --job-id "$JOB" --type straggler --rank 1 --duration 5
python -m resilientml events --job-id "$JOB" --follow
python -m resilientml summary --job-id "$JOB"
```

For a controlled early finish use `python -m resilientml stop --job-id "$JOB"`. After cancellation, `python -m resilientml resume --job-id "$JOB"` reuses the exact configuration and a new generation number. The default policy fails if there is no valid checkpoint. To permit explicit initial-state retries set `--set recovery.missing=initial` when creating the job. A direct interrupt terminates processes without waiting for a final snapshot.

Generate from a retained local checkpoint after training.

```bash
FILE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoints"][0]["path"])' "runs/$JOB/checkpoints/manifest.json")
python -m resilientml generate --checkpoint "runs/$JOB/checkpoints/$FILE" \
  --prompt 'ROMEO:' --max-new-tokens 100 --temperature 0.9 --top-k 20
```

## Profiles and experiments

| YAML profile | Blocks | Width | Heads | Context | Batch per rank | Updates | Save every |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu_smoke | 1 | 32 | 2 | 16 | 4 | 8 | 2 |
| quick | 2 | 128 | 4 | 64 | 16 | 300 | 25 |
| standard | 4 | 256 | 4 | 128 | 32 | 1500 | 50 |
| stress | 6 | 384 | 6 | 256 | 16 | 2000 | 100 |

The standard model has 3,208,960 distinct parameters for 65 characters. It uses learned positions, pre-LayerNorm residuals, causal SDPA, GELU, 4× feed-forward expansion, 0.1 dropout and a tied readout. AdamW defaults to 0.0003, betas (0.9, 0.95), weight decay 0.1 and norm clipping at 1. Warmup runs for 50 successful updates before cosine decay. Adjust sections with repeated `--set section.key=value` flags. See [schema and defaults](src/resilientml/config.py).

```bash
python -m resilientml train --config configs/standard.yaml --world-size 2 \
  --faults configs/fault_scenarios/demo.yaml --set training.accumulation=2
python -m resilientml calibrate --config configs/standard.yaml --device cuda \
  --world-size 2 --target-seconds 480
python -m resilientml benchmark --config configs/cpu_smoke.yaml --world-size 2 --scenario all
python -m resilientml benchmark --config configs/quick.yaml --world-size 2 \
  --scenario scaling --set benchmarking.repetitions=3
```

Calibration measures post-warmup update times and writes a separate `calibrated.yaml` under the trial directory. Pass this file to train after reviewing the step count. Allow additional time for launch, validation, failures and persistence. The 60–120 second quick and 5–10 minute standard GPU budgets are targets. The independent `runtime.timeout` includes initialization and restarts.

## Inspect results

Each `runs/<job-id>/` contains resolved configuration, tokenizer, metadata, current status and a terminal summary. Inspect the following paths.

| Path | Contents |
|---|---|
| checkpoints/manifest.json | Retained immutable generations, hashes, pins and step numbers |
| events/*.jsonl | Per-rank events, supervisor decisions and command requests |
| metrics/rank_*.jsonl | Sample IDs, counters, loss, LR, norm, throughput, timing and optional GPU data |
| metrics/aggregated.csv | Rank-zero stream including globally reduced metrics and replayed steps |
| commands/ | Pending, claimed, completed and failed command records |
| heartbeats/ | Latest atomic record per rank |
| logs/torchrun.log | Worker console output, tracebacks and process exits |
| benchmarks/ and plots/ | Comparison tables, report and SVG in the first trial directory |

Exit codes are 0 for success, 1 for failed training, 2 for input or setup errors, 124 for timeout and 130 for cancellation. The benchmark runner checks the expected terminal failure of the no-recovery trial.

## Verification and design notes

```bash
pytest -q -rs
ruff check .
ruff format --check .
```

Tests use temporary corpora and directories. The distributed suite requires local TCP sockets and sends real signals to test workers. GPU tests skip explicitly on insufficient hardware. Use `pytest -m 'not gpu'` to limit verification to CPU.

- [Architecture](docs/architecture.md) and [DDP synchronization](docs/distributed_training.md)
- [Checkpoint protocol](docs/checkpoint_protocol.md) and [recovery](docs/recovery_protocol.md)
- [Anomaly policy](docs/anomaly_detection.md) and [fault commands](docs/chaos_engineering.md)
- [Benchmark design](docs/benchmarking.md) and [measured CPU trials](docs/measurements/trials.csv)
- [Limitations](docs/limitations.md) and [future integration](docs/future_integration.md)

Use only trusted local run directories. The project assumes one operator and a fixed single-node world. No web service or cloud deployment is included.
