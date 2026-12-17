# Local engineering review and interview guide

## What to demonstrate

Start with a concrete failure. A two-worker job has committed step 4 and completed step 5. Rank 1 dies during the next update. Rank 0 cannot know whether every gradient bucket reached every peer. Continuing with a smaller group would change the effective batch, sample partition and optimizer history. TorchElastic replaces the group. Both new processes reconstruct step 4, replay update 5 and continue. That costs one completed update plus the interrupted window. The command ledger survives separately, so replay does not repeat the kill.

This system favors a simple recovery boundary. Synchronous checkpoints block peers during writing, but there is one immutable snapshot to reason about. There is no partial gradient buffer to resume. A snapshot of the model alone would lose Adam's moving averages, the learning-rate position, mixed-precision scale, dropout randomness and the next examples.

## Trace one update in the code

1. [Supervisor](../src/resilientml/orchestration/supervisor.py) resolves a private copy of the configuration, verifies corpus geometry and records the dataset digest. It starts a single torchrun agent with a finite retry budget. The supervisor observes processes, deadlines and rank files without joining gradient collectives.
2. [Group initialization](../src/resilientml/distributed/context.py) assigns the local device first. The rendezvous key includes the generation. One training process uses the raw model without DDP. Multiple workers use the same optimizer on synchronized replicas.
3. [Decoder](../src/resilientml/models/transformer.py) maps character IDs to token plus position embeddings. Causal attention blocks access to future tokens. Each block normalizes before attention and the MLP, adding each branch to the residual. The vocabulary projection shares the token matrix. Count distinct parameters using model.parameters().
4. [Trainer](../src/resilientml/training/trainer.py) partitions the same seeded permutation without padding. With two ranks, local batch two and two accumulated microbatches, each optimizer update covers eight examples. Dividing each local loss by two and averaging gradients across two replicas gives each equal-length example weight 1/8. no_sync covers forward and backward for the first microbatch. The last backward synchronizes the entire accumulated gradient. A window can cross an epoch, never a train/validation boundary.
5. Healthy ranks vote before backward on finite loss, then unscale, measure and clip gradients and share the invalid flag and maximum norm before stepping. A bad rank vetoes the entire update. AMP backs off the scale after overflow. Only successful steps advance the cosine schedule and checkpoint cadence. Skipped windows still consume data. Validation sums example-weighted losses and counts without duplicating a padded tail.
6. [Checkpoint manager](../src/resilientml/checkpointing/manager.py) gathers rank state, checks progress agreement, serializes on rank zero, flushes, verifies and publishes a unique payload. The manifest rename is the commit point. Only then may retention remove obsolete files. A collective releases peers on success. Exceptions escape to the agent without an exception-path barrier.
7. [Recovery](../src/resilientml/reliability/recovery.py) loads the newest candidate readable by everyone. Each worker restores its own consumed cursor and random streams after model initialization. A dedicated loader generator keeps loader setup from consuming dropout randomness. For exactness, compare sample order, parameters, optimizer moments, scheduler and final loss. Matching final step alone proves little.

## Findings and defenses

| Risk found | Change | Evidence to inspect |
|---|---|---|
| A reader with a missing file could skip a collective other ranks entered | Agree on manifest contents and vote on each candidate before loading. Reject unsupported versions and mismatched rank/step metadata | test_asymmetric_checkpoint_read and test_invalid_manifest |
| A restart during stop could return to training. A late STOPPED event could be missed | Persist claim generation before rename, honor stop on retries of that launch, monitor claimed stops and drain logs after checking agent exit | test_stop_after_claim and test_manual |
| A manual resume could overwrite history before detecting changed settings | Validate against the saved resolved config before rotating metadata. Each launch gets a private config copy | test_resume_guard |
| A killed writer could leave half a JSON line joined to the next generation | A replacement rank repairs only its incomplete trailing record before opening the stream. Finished lines are preserved | test_partial_log, including exact 4 KiB boundaries |
| Manually reducing the AMP scale preserved earlier successful growth credit | Reset the scaler growth counter during coordinated backoff. Checkpoint the updated scaler | test_cuda_overflow_restart checks the skipped update, LR, restored step, growth counter and final scheduler |
| A background thread could publish a mixture of phase and progress values | Snapshot the phase, step and progress timestamp under a lock. Write to disk outside the lock | Heartbeat.mark and publish, supervisor hang test |
| Forked data workers can inherit runtime locks. Suspended iterators and NVML initialization held resources | Spawn loader processes, close generators on restoration or exit, initialize telemetry lazily and pair initialization with shutdown | test_prefetch and test_nvml_cleanup. The latter isolates the optional-library error path |
| GPU scalar reads could synchronize once per checkpoint tensor. One-rank timing allocated a redundant GPU tensor | Batch finite flags by device, skip integer buffers, keep local timing on the host, release checkpoint peers with a tensor | test_bad_snapshot and real CUDA runs. No isolated performance gain claimed |
| A missing custom corpus could silently select Shakespeare. Text generation changed training mode | Restrict downloads to the default cache, validate sampling temperature and restore mode in finally | test_custom_corpus_missing and test_generation_mode |
| Different benchmark arms could use different corpora or silently inherit a skip policy | Pin the first trial's digest, make recovery scenarios explicit, reject incompatible retry settings, and restrict scenario files to training | test_plan_isolation and the CPU benchmark runner |
| Validation could be mistaken for progress and reporting could hide an update lost during checkpoint writing | Record completed updates before persistence, publish terminal status after final reporting and leave an unknown restore step null | Rank JSONL, event timeline and terminal summary |

Fault commands are at most once for destructive operations. There is an unavoidable gap between the durable claim and the OS signal. An unresolved claim is possible. Stop is deliberately idempotent. The only automatic process restart owner is TorchElastic. Adding a second retry loop to the supervisor would risk duplicate agents and conflicting writers.

The review kept a single trainer, the standard DataLoader and one shared filesystem. No communication framework, model wrapper or background checkpoint service was added. The cost is a small safety collective on each microbatch and a full-state write on each commit. Increasing the checkpoint interval reduces write frequency but increases potential lost work. With uniformly distributed failures and fixed interval K, the expected number of completed updates lost is approximately (K − 1)/2, ignoring extra best and manual saves. This estimate assumes a model of failures. The actual distribution was not measured.

## Reproduce on WSL

From the repository root in WSL with the GPU visible, use the existing environment.

```bash
source ~/.venvs/resilientml/bin/activate
nvidia-smi
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
pytest -q -rs --tb=short
bash scripts/run_single_gpu.sh
bash scripts/run_fault_benchmark.sh
```

For an independent Python 3.12 environment, install the tested PyTorch build before installing the project.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e '.[dev,gpu]'
```

For a focused interview demonstration run the following tests with terminal output enabled.

```bash
pytest -q -s tests/test_elastic.py::test_ddp_equivalence
pytest -q -s tests/test_elastic.py::test_asymmetric_checkpoint_read
pytest -q -s tests/test_training.py::test_exact
pytest -q -s tests/test_review.py::test_cuda_overflow_restart
pytest -q -s tests/test_supervisor.py::test_two_restarts
```

Check the baseline's update IDs against replay by global step. In a restored generation step numbers can repeat. Compare generation and step together. The single-worker versus DDP gradient test disables dropout and uses FP32 tolerances because reduction order differs. The same-topology CPU replay test uses exact equality. GPU recovery checks state and continuation, without asserting bitwise reproducibility.

## Kaggle validation on two Tesla T4 GPUs

The following results were reported by the project owner from Kaggle before the BF16 test fix.

| Test | Observed result | Coverage |
|---|---|---|
| `test_cuda_overflow_restart` | Passed | FP16 overflow handling and restart |
| `test_cuda_precision[fp32]` | Passed | FP32 training |
| `test_cuda_precision[bf16]` | Failed | The test tried to run on unsupported hardware. Configuration validation rejected the request. |
| `test_cuda[1]` | Passed | Single-GPU FP16 training |
| `test_cuda[2]` | Passed | Two-rank FP16 NCCL training with crash and NaN recovery |

The original test used PyTorch’s default BF16 probe, which can include emulation. ResilientML requires native support. The [shared check](../src/resilientml/config.py) examines every participating visible CUDA device, from index zero through world size minus one. Each must have compute capability 8.0 or higher. The Tesla T4 has capability 7.5. The single-device precision test checks only index zero because it launches one worker.

An explicit BF16 job on unsupported hardware still fails before launch and lists the incompatible device indices. The BF16 execution test now skips on that hardware. For a repeat run of these five tests on two T4s, the expected outcome is four passes and one skip. This is a prediction pending a Kaggle rerun. Native BF16 execution was not validated on T4.

## Limits of the evidence

A local CUDA process exercises device placement, AMP and GPU memory accounting. It cannot validate NCCL across devices. Gloo tests expose mismatched collective ordering but cannot establish NCCL performance or behavior. The project assumes trusted local run directories, fixed world size and atomic same-filesystem renames. A process kill is not a physical power-loss test. The application deadline can be exceeded by blocking setup and process cleanup. See [verification history](../IMPLEMENTATION_STATUS.md), [limitations](limitations.md) and [benchmark definitions](benchmarking.md).

## Interview questions to practice

**How do you know the parameter count is right?** For width D and expansion four, the attention and feed-forward matrices use 12D² weights per block. Projection biases contribute 9D and the two affine LayerNorms add 4D. Add D times vocabulary plus context for the embeddings, then 2D for final normalization. Tying the head means its weights are already counted. For D = 256, four blocks, vocabulary 65 and context 128 the formula gives 3,208,960. The training event independently records the sum over distinct parameters.

**Why compare optimizer moments in the distributed test?** At the first AdamW update, the normalized parameter change can be nearly insensitive to a constant gradient scaling error. The first moment is proportional to the gradient. Comparing it alongside sample IDs and validation loss makes a missing accumulation divisor easier to detect. The test uses a fixed corpus and disables dropout to isolate gradient averaging.

**Why check more than a heartbeat?** A Python publisher thread can run while the training thread is stuck in a collective. Compare the age of the last publication, phase progress, the last successful update and whether the PID still belongs to this launcher. A long validation phase needs a different deadline from a short training step. A worker that died during communication cannot participate in a final recovery vote.

**Which throughput number should I quote?** In the [review quick run](measurements/local_review/fp16_quick.json), 300 × 16 × 64 = 307,200 tokens were processed in 13.39 seconds of job time, or roughly 22,900 tokens per second end to end. The reported update-only figure is about 94,100 tokens per second. It excludes launch, validation, logging outside updates and checkpoint pauses. State the denominator and workload. A short one-GPU demonstration cannot predict multi-GPU efficiency.

**Which guarantee would fail first on an untrusted host?** The manifest hashes detect accidental damage. A writer with permission to replace both the manifest and payload can replace the hash too. Restricted loading and generated paths reduce exposure, but trusted local storage is a prerequisite. Any future externally exposed control system would need its own isolation and authorization.
