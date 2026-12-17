# ResilientML service

Run one Uvicorn worker on Linux or WSL2 with Python 3.11+, loopback TCP, a private local filesystem, /proc and Linux PID descriptors. From the repository root, start a CPU service with the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[api,dev]'
export RML_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn resilientml.api.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers --ws-max-size 4096
```

Save the token privately for the client before starting the server. Swagger UI at [localhost:8000/docs](http://localhost:8000/docs) accepts the bearer token through **Authorize**. The first launch downloads Tiny Shakespeare and verifies its digest. For offline use, copy the original `data-cache/input.txt` to `$RML_HOME/data-cache/input.txt` before launch. Use Ctrl-C for graceful shutdown.

## Run and recover

Use the same token in the client shell. The empty object starts two CPU workers with Gloo. Set `JOB` to the returned ID. Run each command separately as the job progresses.

```bash
API=http://127.0.0.1:8000/api/v1
AUTH="Authorization: Bearer $RML_TOKEN"
curl -sS -H "$AUTH" --json '{}' "$API/jobs"
JOB=replace_with_id
curl -sS "$API/jobs/$JOB"
# Once RUNNING, request a manual checkpoint.
curl -sS -H "$AUTH" -X POST "$API/jobs/$JOB/checkpoint"
curl -sS "$API/jobs/$JOB/checkpoints"
# Wait for a committed checkpoint and at least one second after the request.
curl -sS -H "$AUTH" --json '{"type":"worker_crash","rank":1}' "$API/jobs/$JOB/faults"
curl -sS "$API/jobs/$JOB/commands"
curl -sS "$API/jobs/$JOB/events?limit=100"
curl -sS "$API/jobs/$JOB/summary"
```

A 202 response acknowledges acceptance. Watch for FAULT_INJECTED, CHECKPOINT_RESTORED and RECOVERY_COMPLETED. The last event follows the first successful update after restore. Faults accept a zero-based rank and an optional UUID `command_id`. Reuse that UUID to retry the same request. A different payload with that ID conflicts. The spool records pending, claimed, completed and failed actions. A crash acknowledgement means dispatch. At exit the service labels leftover pending requests expired and unfinished claims unresolved.

Other fault types are `nan_loss`, `straggler` (optional `duration_seconds` in (0, 10], default 5), `checkpoint_interruption` and `checkpoint_corruption`. The last two require rank zero. Corruption requires two committed checkpoints. All disruptive faults except stragglers require at least one. The engine has a finite restart budget. Stop takes priority over pending work.

## HTTP contract

All paths below start with `/api/v1`. Lists of jobs, commands, events and metrics take `offset` and `limit` (default 50, maximum 200). Jobs and commands are newest first. Event and metric offsets follow indexed publication order.

| Method | Path | Result |
| --- | --- | --- |
| GET | /health, /ready, /system/resources | Liveness, database and service readiness, capacity |
| POST | /jobs | Accept profile cpu_demo or quick, device cpu or cuda, integer world_size |
| GET | /jobs, /jobs/{id} | Jobs and lifecycle details |
| POST | /jobs/{id}/stop, /jobs/{id}/checkpoint | Request stop or snapshot with an empty body |
| POST | /jobs/{id}/faults | Submit one bounded fault |
| GET | /jobs/{id}/commands | Command receipts and results |
| GET | /jobs/{id}/metrics, /jobs/{id}/events | Per-rank measurements and engine events |
| GET | /jobs/{id}/workers, /jobs/{id}/checkpoints | Current generation heartbeats and retained manifest entries |
| GET | /jobs/{id}/summary | Engine summary when published |

Errors use `{"error":{"status":409,"message":"Training capacity exhausted"}}`. Unknown jobs and missing summaries return 404. Invalid inputs return 422, conflicts 409, cooldown or traffic limits 429, full storage 507. POST bodies must fit 4096 bytes with fixed length.

## WebSocket

Connect to `ws://127.0.0.1:8000/ws/v1/jobs/{id}?after=0`. A Python client can replay and follow a run.

```python
import json
import os
from websockets.sync.client import connect

with connect(f"ws://127.0.0.1:8000/ws/v1/jobs/{os.environ['JOB']}?after=0") as ws:
    for raw in ws:
        message = json.loads(raw)
        print(message["sequence"], message["type"], message["payload"])
```

Export JOB first. Each JSON message has `version` (1), `job_id`, UTC `timestamp`, `type`, integer `sequence` and object `payload`. SNAPSHOT includes job, workers and latest cursor. METRIC carries global_step, generation, rank, loss, lr, tokens_per_second, step_seconds and worker_state. CUDA provides memory bytes and optional NVML samples. Engine event types carry severity, message, metadata, rank, generation and step. HEARTBEAT refreshes job and workers about once per second. TERMINAL includes the job and available engine summary with lost_steps and recomputed_steps, then closes the socket.

Persist the last processed sequence and reconnect with `after` set to it. Snapshot, heartbeat and terminal frames repeat the cursor. The service indexes complete JSONL lines by source and byte range in stream.idx. A single tailer shares live batches. Each socket buffers four batches and replays gaps from disk. A slow send times out after five seconds. Replay is available while the job is retained.

## Ownership and limits

A service-directory lock admits one API owner. SQLite in WAL mode stores job state, launch choices, timestamps, exit codes, artifact locations and command metadata. The launch YAML and combined stdout/stderr live in launches/. The supervisor owns runs/{id}/, its status, summary, event streams, manifest and command spool. Detailed metrics stay in the engine files.

QUEUED reserves capacity. STARTING covers initialization. TRAINING and CHECKPOINTING map to RUNNING. Failure detection, restart and restore map to RECOVERING. STOPPING precedes controlled cancellation. COMPLETED, STOPPED and FAILED are terminal. Service deadlines force FAILED even if the engine reports cancellation during cleanup. The supervisor starts in a separate session and receives SIGTERM on parent death. On shutdown the service requests a boundary stop, then escalates to termination and PID-descriptor cleanup across tagged descendant sessions. On restart it removes surviving tagged processes, drains logs and reconciles terminal status. Incomplete jobs fail without relaunch. Exit codes lost across a restart remain null.

Set variables in the shell or use .env with Compose. Local Uvicorn reads the process environment.

| Variable | Default | Meaning |
| --- | --- | --- |
| RML_HOME, RML_CONFIGS | service-data, configs | Private service root and trusted profile directory |
| RML_TOKEN, RML_ORIGINS | empty | POST bearer secret and comma-separated exact browser origins |
| RML_CPU_WORKERS, RML_GPU | 2, false | CPU rank cap and GPU opt-in |
| RML_RUNTIME, RML_GRACE | 600, 15 | Seconds before timeout and cooperative stop allowance |
| RML_RETAIN, RML_DISK_MB | 10, 2048 | Job count and soft service storage budget in MiB |
| RML_COOLDOWN | 15 | Seconds after faults, at least the straggler duration |
| RML_REQUESTS, RML_SOCKETS | 120, 8 | Requests per peer per minute and total open sockets |

The service rejects concurrent launches. It prunes old terminal jobs at admission, skipping active subscribers, and checks storage about once per second. Writes can overshoot the budget. Use a filesystem quota for a hard limit. Cleanup can extend runtime. Only one trusted operator domain is supported. Empty RML_TOKEN permits writes. Reads and WebSockets are public. Before any public exposure, set a secret, restrict origins, terminate TLS and enforce access and traffic limits at a trusted proxy. Never embed the operator secret in a public client. Keep the volume private.

## Calibration, containers and tests

Measure on the deployment CPU under the same limits. Run `python -m resilientml calibrate --config configs/cpu_demo.yaml --target-seconds 240` outside the service directory. Review the suggested steps and adjust only training.max_steps in the trusted CPU profile. Measure a full run and leave time for initialization, validation, checkpoints and recovery under the 600-second cap. No training delays are added to the demo.

```bash
cp .env.example .env
# Set RML_TOKEN in .env or the shell.
docker compose up --build -d
docker compose ps
curl -fsS http://127.0.0.1:8000/api/v1/ready
docker compose down
```

Compose binds loopback and persists SQLite, the corpus cache and runs in a named volume. It uses a non-root CPU container with two CPUs and 6 GiB of memory. Rebuild after changing profiles. For optional CUDA, install CUDA-enabled PyTorch locally with `pip install -e '.[api,gpu]'` after selecting the compatible torch build, set RML_GPU=true and request `{"profile":"quick","device":"cuda","world_size":1}`. For Docker, build with `--build-arg TORCH_INDEX=<compatible PyTorch CUDA wheel index>` and use `docker run --init --gpus all --shm-size=1g -p 127.0.0.1:8000:8000 -v rml-gpu:/var/lib/resilientml -e RML_GPU=true -e RML_TOKEN <image>` on an NVIDIA container host. Multiple GPUs require NCCL.

Run `python -m pytest -q tests/test_api.py` for backend tests and `python -m pytest -q -rs` for the full suite. Install the api and dev extras first. Integration tests need local TCP and start real workers in temporary directories.
