# ResilientML implementation report

This report records the initial implementation. The [engineering review](docs/engineering_review.md) and [verification log](IMPLEMENTATION_STATUS.md) supersede its earlier hardware and test status.

## Scope and engineering decisions

A fresh Git repository was created in the isolated resilientml directory. The installable Python project trains the decoder directly in PyTorch. Standard configuration yields 3,208,960 trainable parameters on the 65-character corpus. CPU validation used the 15,360-parameter smoke configuration for Tiny Shakespeare and smaller vocabularies for controlled fixtures. The focus was recovery correctness and observability. No cloud resources, API or frontend were provisioned.

- The CLI and orchestration package own validated job creation, process lifetime, heartbeats, command delivery and local inspection. Only TorchElastic restarts worker groups. The supervisor enforces one active job per runs directory.
- Models and data contain a tied decoder, SDPA, generation, verified corpus cache and deterministic next-token windows. Training and distributed contain the optimizer loop, AMP, rank setup, sharding, accumulation and unpadded validation.
- Checkpointing uses synchronous rank-zero publication, complete state, restricted loading, per-rank RNG and consumed cursors, immutable payloads and a SHA-256 manifest. Reliability owns numerical policies, heartbeat phases, replay and real fault dispatch. Command state is independent of restored training state.
- Observability and benchmarking write versioned events and metrics, summaries, CSV tables, comparisons and SVG plots. Configs, scripts, tests, docs and the Kaggle notebook sit alongside src/resilientml. See [README](README.md) for runnable examples and [phase log](IMPLEMENTATION_STATUS.md) for development checks.

## Environment and executed checks

Tested on x86-64 WSL2 Linux with Python 3.12.3, torch 2.16.0+cpu, NumPy 2.5.5, PyYAML 6.0.5, pytest 9.2.0 and Ruff 0.17.8. System ensurepip and torch were absent. A temporary environment was bootstrapped in /tmp/rml-env. Distributed commands required authorized local socket access. The original Tiny Shakespeare input was downloaded from the specified URL and pinned to SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.

Representative commands executed from the repository, with temporary paths for isolated tests and outputs.

```bash
git init
pip install --no-build-isolation --no-deps -e .
torchrun --standalone --nproc-per-node=2 -m resilientml.worker /tmp/rml-ddp1
pytest -q tests/test_training.py
pytest -q tests/test_elastic.py tests/test_benchmarks.py -x
pytest -q -rs
python -m resilientml benchmark --config configs/cpu_smoke.yaml --world-size 2 --scenario all
python -m resilientml benchmark --config configs/cpu_smoke.yaml --world-size 2 --scenario overhead --set benchmarking.repetitions=3
python -m resilientml benchmark --config configs/cpu_smoke.yaml --world-size 2 --scenario scaling --set benchmarking.repetitions=2
python -m resilientml generate --checkpoint "$(ls runs/f526*/checkpoints/*000008*.pt)" --prompt ROMEO: --max-new-tokens 30
ruff check .
ruff format --check .
python -m pip check
python -m pip wheel . --no-deps --no-build-isolation -w /tmp/rml-wheel
```

The direct worker command used a prepared experiment directory. For an independent run use the supervisor via the README. The wheel built successfully, its ZIP integrity and trainer module were checked, and pip reported no broken dependencies. Shell syntax and notebook cell compilation were checked. Notebook execution requires Kaggle GPUs.

## Issues encountered

- The sandbox denied rendezvous sockets. Real distributed tests were rerun with loopback access. Six initial injector tests exposed construction before device assignment. Reordering initialization fixed them.
- The first eight-scenario sweep stopped during checkpoint corruption. The log recorded a Gloo connectFullMesh timeout after restart, followed by a supervisor error when reading a temporarily missing heartbeat. Generation-specific rendezvous keys, phase deadlines and resilient heartbeat reads were added. The new sweep completed all expected outcomes. The original failure remains in the ignored local run tree for diagnosis.
- A new single-versus-distributed update test agreed on gradient moments but differed on validation loss by 0.00108. Local batch size had changed the validation prefix. Validation now uses the effective global batch, so comparisons cover equal numbers of tokens. The earlier scaling comparison was excluded. The eight-scenario and repeated overhead trials below predate this change and used the same eight validation examples in each arm. Set training.validation_batches=1 for that prefix on the current two-worker smoke profile.

## Measured CPU experiments

One complete sweep used two Gloo ranks, 8 updates, 4 windows per rank, 16 tokens per window, seed 42, checkpoint interval 2 and a step-5 trigger. Each job uses a separate interpreter and agent. See [raw trial data](docs/measurements/trials.csv) and [plot](docs/measurements/runtime.svg).

| Scenario | Outcome | Wall seconds | Restore step | Lost steps | Dispatch to recovery seconds |
|---|---|---:|---:|---:|---:|
| Baseline | Completed | 4.773 | — | 0 | — |
| Checkpoint | Completed | 4.968 | — | 0 | — |
| Crash, no retries | Expected failure | 4.194 | — | 1 | — |
| Crash, retries | Completed | 8.016 | 4 | 1 | 2.868 |
| NaN | Completed | 8.829 | 4 | 1 | 3.383 |
| Straggler | Completed | 5.513 | — | 0 | — |
| Corruption | Completed | 8.143 | 2 | 3 | 2.912 |
| Interrupted commit | Completed | 7.756 | 4 | 1 | 2.566 |

All four attempted recoveries in this sweep reached a successful subsequent update. The rank-1 crash was observed after 0.039 s, replacement rank zero started after 1.663 s and checkpoint loading took 0.014 s. With a 0.25 s simulated delay, the slowest update took 0.274 s. In the checkpoint arm without a delay it took 0.009 s. All completed rank-zero sample sequences and update losses matched the baseline at each corresponding step, including replay. Final training loss was 4.137397. Generation produced 30 sampled characters from a saved checkpoint. These short runs do not establish language quality.

The sweep's paired wall-time overhead was 4.10%. Four commits accounted for 0.146 s through publication. [Three additional pairs](docs/measurements/overhead/trials.csv) measured +8.87%, −2.48% and +9.29%. Their mean job durations were 4.651 s baseline and 4.868 s checkpointed. Startup and host noise dominate this tiny workload. Do not generalize to long GPU jobs.

The [corrected strong-scaling pairs](docs/measurements/scaling/report.json) compared one CPU rank with batch 8 against two ranks with batch 4 each. Each used eight updates and sixteen validation examples per evaluation. Speedups were 0.972× and 1.008×, with efficiencies of 48.6% and 50.4%. The results include startup. Two trials cannot establish a stable scaling trend.

## Verification and remaining work

The final suite had **26 passed, 0 failed, 2 skipped in 79.30 seconds**. The skipped tests require one and two CUDA devices respectively. CPU coverage includes exact optimizer, model, scheduler, counters, loss and data order after restore, prefetch replay, an external SIGKILL, Gloo synchronization with accumulation, matching Adam moments and validation against an equivalent local update, retries, stale heartbeats, live timeout with worker cleanup, CLI data artifacts, control requests and cancellation followed by resume. The single-versus-DDP moment check uses relative tolerance 1e-5 and absolute tolerance 1e-7 for reduction order. Same-topology deterministic CPU replay uses exact tensor equality.

A [separate two-restart test](docs/measurements/recovery.json) ran a manual checkpoint command, killed rank 1 after step 3, injected NaN on rank 0 after step 5, delayed rank 1 after step 7 and reached step 12. Both generations restored, each replaying one update. The resulting one coordinated NaN anomaly produced two rank reports. Earlier [sweep summaries](docs/measurements/summaries.json) counted individual rank reports in the anomalies field. The current summary keeps these counts separate.

For independent verification install the project from the README and run the following from its root.

```bash
pytest -q -rs
bash scripts/run_cpu_demo.sh
bash scripts/run_fault_benchmark.sh
python -m resilientml train --config configs/quick.yaml --device cpu --world-size 2
```

Use the README's second terminal instructions to observe an interactive restart. Compare the manifest and rank events, confirm only one completed record for each destructive command, then inspect summary.json. The automatic tests exercise the same operations with controlled fixtures. The checked-in measurements are historical evidence. Fresh run IDs and times will differ.

CUDA access was unavailable. Use [Kaggle verification](docs/kaggle_setup.md) for single-device and dual-T4 validation of FP16, NCCL, crash recovery, NaN handling, memory counters and optional telemetry. GPU bitwise reproducibility, optional compilation, absolute runtime targets, full standard or stress training and durability under hardware power loss remain unverified. See [limitations](docs/limitations.md) for filesystem, trust, timeout and delivery assumptions. The local project uses the MIT license. Dataset bytes and local experiment outputs are excluded from the source package.
