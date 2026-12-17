# ResilientML

Train a small Transformer on Tiny Shakespeare and test how it recovers from worker crashes, NaN losses, and corrupted checkpoints. ResilientML runs on a single Linux host with CPU workers or CUDA GPUs.

## Quick start

Use Python 3.11 or newer on Linux or WSL2. For GPU training, install a CUDA-enabled build of PyTorch before installing the project dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m resilientml train --config configs/cpu_smoke.yaml
```

The first run downloads Tiny Shakespeare to `data-cache/input.txt`. Each job writes checkpoints, metrics, and events to `runs/<job-id>/`.

## Test recovery

Start two CPU workers from the repository root.

```bash
python -m resilientml train --config configs/quick.yaml --device cpu --world-size 2 --set training.max_steps=2000 --set runtime.timeout=900
```

In a second terminal, activate the same environment and set `JOB` to the printed job ID. Wait for a checkpoint to appear before stopping rank 1.

```bash
export JOB=your-job-id
python -m resilientml checkpoints --job-id "$JOB"
python -m resilientml fault --job-id "$JOB" --type worker_crash --rank 1
python -m resilientml events --job-id "$JOB" --follow
```

Look for `RECOVERY_COMPLETED` to confirm the workers resumed training.

## GPU training

The CLI launches one worker per GPU. Multi-GPU training uses NCCL. Use FP16 on Tesla T4 GPUs. BF16 requires compute capability 8.0 or higher on every participating GPU.

```bash
python -m resilientml train --config configs/quick.yaml --device cuda
python -m resilientml train --config configs/standard.yaml --device cuda --world-size 2
```

For Kaggle, see the [two-GPU notebook](notebooks/kaggle_quickstart.ipynb).

## Tests

```bash
python -m pytest -q -rs
```
