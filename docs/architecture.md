# Process ownership

The CLI and the Python control functions share a directory rooted at the caller's working directory. The foreground supervisor holds a nonblocking file lock on `runs/.active`. It allocates a UUID, checks configuration and dataset geometry, pins a digest and starts a new session with an argument list. The child runs the torchrun module. One elastic agent supervises all local worker processes.

The supervisor has no process-group membership. It reads atomic heartbeat records and tails event files by byte position. A rank failure can leave DDP collectives blocked. Monitoring and signalling still work without a successful collective. A healthy run passes through IDLE, INITIALIZING and TRAINING, with transient CHECKPOINTING states. A failure leads through FAILURE_DETECTED, RESTARTING and RESTORING_CHECKPOINT. A terminal status is COMPLETED, FAILED, TIMED_OUT or CANCELLED. A manual resume preserves earlier streams and advances the generation counter.

Each worker owns a Trainer, optimizer, scaler, detector, cursor, RNG streams and heartbeat publisher. Only rank zero publishes checkpoint manifests and claims commands. Each rank writes its own events and metrics. The supervisor assembles summaries after torchrun exits. Selection of the corpus, model and optimizer lives outside process management.

The launcher's main responsibilities are in `orchestration/supervisor.py`. Read `worker.py`, `distributed/context.py`, then `training/trainer.py` to follow a generation. See `orchestration/control.py` for the public entry points.
