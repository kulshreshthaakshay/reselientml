# Implementation log

Fresh nested Git repository on WSL. System Python 3.12 lacks PyTorch and ensurepip. Using an isolated CPU test environment. NVIDIA runtime unavailable here.

1. Installed editable package. Profile validation, atomic records and layout passed (2 tests). GPU resolution untested.
2. Model and tokenizer tests passed (2). Standard parameter count 3,208,960 for 65 tokens. SDPA on GPU unverified.
3. Controlled learning and scheduler test passed. Tiny Shakespeare CPU run reached step 8 and validated twice. No AMP hardware available.
4. Sandbox denied TCP rendezvous. Authorized loopback torchrun succeeded (2 Gloo ranks, accumulation 2, 8 steps). Checked reduced losses, gradient norms, validation and disjoint IDs. NCCL untested.
5. Three training/checkpoint tests passed, including exact CPU replay over an epoch, incompatible config rejection, retention, corruption fallback and pre-manifest interruption. Power-loss durability depends on filesystem.
6. Live SIGKILL test passed. Both new Gloo workers restored and reached step 24. Four local tests passed including both no-checkpoint policies. Supervisor-level recovery timing pending.
7. Five local tests passed including rolling spike detection and stale heartbeat classification. Distributed injection and supervisor enforcement follow in phases 8–9.
8. Fixed injector construction before device assignment (6 initial failures, all passed on rerun). Both live distributed tests passed, including one-rank NaN and Inf, short straggler and hang, consistent skip and LR behavior. Destructive commands to be checked with supervisor.
9. Six supervisor tests passed for corruption fallback, interrupted commit, exhausted budget, stale hang termination and recovery, timeout, manual save and cancellation. CLI help inspected. Host SIGKILL of supervisor outside scope.
10. Initial benchmark reached Gloo connectFullMesh timeout during corruption recovery and the supervisor encountered a disappearing heartbeat. Added generation-scoped PrefixStore, bounded initialization, monitoring during replacement and missing-file handling. Re-ran all eight Tiny Shakespeare CPU scenarios with expected terminal states. Four distributed, calibration and comparison tests passed. GPU telemetry and real scaling remain unverified.
11. Added four scripts, Kaggle notebook, documentation, measured reports and wheel. Initial full suite passed 24 with two GPU skips. Additional update equivalence test exposed unequal validation sample counts under strong scaling. Fixed prefix sizing using effective global batch and reran the suite. Final 26 passed, 0 failed, 2 CUDA skips. Ruff, pip check, wheel ZIP inspection, notebook compilation, shell syntax and local docs links passed. Hardware and durability caveats are in IMPLEMENTATION_REPORT.md.

## Follow-up • Local single-GPU verification

WSL2 exposed the NVIDIA GeForce RTX 4050 Laptop GPU outside the sandbox. The local environment at `~/.venvs/resilientml` uses Python 3.12, PyTorch 2.14.1+cu130 and CUDA toolkit runtime components 13.0.3.0. The existing driver was unchanged. Activate with `source ~/.venvs/resilientml/bin/activate` in WSL.

- pip check, an FP16 CUDA matrix product and `pytest -q 'tests/test_supervisor.py::test_cuda[1]'` passed.
- A 30-step FP16 check completed in 7.71 s. All three checkpoint files passed checksum and state inspection.
- `bash scripts/run_single_gpu.sh` completed all 300 quick-profile updates on Tiny Shakespeare in 13.24 s. Training loss moved from 4.2186 to 2.5828. Final validation loss was 2.5523. There were 0 skipped updates, 0 detected anomalies and 12 commits. Verified all three retained checkpoints including CUDA RNG and scaler state. Local run ID 1c322e6138d94ef7bc6825b63265b97b.
- This supersedes the earlier single-GPU availability limitation. GPU recovery, multi-GPU and Kaggle validation remain separate work.

## Engineering review • Local single GPU

Reviewed the 80 original repository files against the initial source archive, including module code, tests, configs, scripts, notebook, documentation and benchmark artifacts. The only original project file differing from that archive at review start was this log. Examined the two earlier CUDA runs (30 files) and verified all six retained payloads against their manifests, saved training configurations, tokenizer, rank progress, CUDA RNG and FP16 scaler. The reusable WSL environment remains outside the repository.

See the [review and interview guide](docs/engineering_review.md) for findings, tradeoffs and commands. Changes cover coordinated restore votes, AMP backoff, heartbeat consistency, loader and telemetry cleanup, checkpoint finite checks, stop persistence, resume compatibility, event completion and recovery from interrupted JSONL writes. The benchmark runner now pins its corpus across paired trials. The local demo and source artifacts were rebuilt without changing the GPU driver.

### Checks executed

- **Final run of all 43 collected tests** on WSL2, NVIDIA RTX 4050 Laptop GPU, Python 3.12 and PyTorch 2.14.1+cu130. `pytest -q -rs --tb=short` reported **42 passed, 0 failed, 1 skipped in 116.73 seconds**. The skipped test was the two-CUDA-device NCCL case. Earlier review runs passed 36 and then 39 tests with that same skip as coverage expanded.
- The final suite includes four incomplete-log suffix sizes (1, 4096, 5000 and 8192 bytes). During inspection, an exact multiple of the backwards scan buffer exposed a truncation edge case. It was corrected before the final run.
- Real one-rank FP32, BF16 and FP16 training passed. The [FP16 recovery test](docs/measurements/local_review/fp16_recovery.json) skipped an unsafe infinite-gradient update, preserved the learning rate, reset growth credit and recovered from a NaN at step 3. It restored step 2, replayed one update and reached step 8. This demonstrates successful continuation. GPU replay bitwise equality was not tested.
- Two CPU Gloo ranks passed gradient equivalence, accumulation, external kill, coordinated numerical skip, two successive restarts, cancellation, timeout and process cleanup checks. The new asymmetric-read test ran with a rank-specific payload view. Both ranks restored step 1 when rank 1 lacked step 2. Both returned no checkpoint when rank 1 could read neither generation.
- `bash scripts/run_single_gpu.sh` completed 300 steps and 307,200 tokens in 13.390 s with no skips or anomalies. Training loss ended at 2.5828, validation at 2.5523. There were 12 commits and 3 retained checkpoints, each verified. The [quick run](docs/measurements/local_review/fp16_quick.json) matched the earlier uninterrupted GPU run at every logged loss, validation value, learning rate and sample ID, as well as every final model tensor. These were two uninterrupted runs on the same machine.
- `bash scripts/run_fault_benchmark.sh` produced [eight new two-rank Gloo trials](docs/measurements/local_review/cpu_trials.json). Seven completed and the zero-retry case failed intentionally. The four restart trials replayed 1, 1, 3 and 1 steps respectively for crash, NaN, damaged latest payload and interrupted commit. All recorded rank-zero training losses and sample IDs matched baseline at the corresponding steps, including replay.
- Ruff lint and format checks, pip dependency check, shell syntax, notebook cell compilation, documentation link checks, structured artifact parsing and wheel build passed. The wheel was compared byte-for-byte with the Python modules. The notebook was not executed on Kaggle. Multiple CUDA devices, optional torch.compile and physical power loss were not tested.

**Phase decision** — Local CPU and single-GPU acceptance criteria passed. No next-phase work has started. Two-GPU NCCL validation requires different hardware.

## BF16 compatibility review • Kaggle dual Tesla T4

- The [owner-reported Kaggle run](docs/engineering_review.md#kaggle-validation-on-two-tesla-t4-gpus) passed FP32, FP16 overflow/restart, single-GPU FP16 and two-GPU NCCL tests. The BF16 test failed because the old test guard accepted emulated support while the validator required native support.
- The shared check now requires compute capability 8.0 or higher on every participating CUDA device. Unsupported BF16 configurations still fail validation. The execution test skips when native support is unavailable.
- Local verification with PyTorch 2.14.1+cu130 on one RTX 4050 Laptop GPU (8.9) ran `python -m pytest -q -rs --tb=short`. **48 passed, 0 failed, 1 skipped in 119.05 seconds**. Native BF16 passed locally. Only the two-GPU test skipped. Six capability regressions passed, including mixed-device groups. Ruff lint, formatting and Git whitespace checks passed.
- A separate simulated 7.5 device with emulation reported as supported produced the expected BF16 test skip. No post-fix Kaggle rerun was performed. Native BF16 execution was not validated on T4.
