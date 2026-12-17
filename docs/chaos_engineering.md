# Fault commands

Use the CLI in the same working directory as training. A YAML file passed with `--faults` contains a top-level faults list. [The example](../configs/fault_scenarios/demo.yaml) targets two ranks and needs more than 400 steps. Use the standard profile. An interactive command can supply a future `--trigger-step`. A trigger of five means five successful updates have completed and update six has yet to start.

| Type | Action and evidence |
|---|---|
| worker_crash | The selected worker records dispatch then sends itself SIGKILL. Check the agent exit record and new generation. |
| nan_loss | One loss becomes NaN before the collective safety vote. Check ANOMALY_DETECTED on both ranks. |
| inf_gradient | One gradient becomes infinite after backward. Check the blocked step or AMP overflow event. |
| straggler | A bounded worker sleep increases step time. Compare preflight waits, peak latency and throughput. |
| hang | A bounded sleep also suppresses heartbeat publication. Use a duration above the stale threshold to test supervision. |
| checkpoint_corruption | Rank zero verifies a predecessor, replaces the latest payload with invalid bytes and exits. Use only an isolated disposable run. |
| checkpoint_interruption | Rank zero exits after publishing an unreferenced payload. Verify the previous commit is selected. |
| checkpoint | All ranks snapshot at a safe boundary. |
| stop | Stop takes priority. Commit a final snapshot when enabled and exit cooperatively. |

Durations are in seconds, default five, maximum 3600. Delays model worker slowness. They do not emulate network packet behavior. Checkpoint operations require rank zero and enabled checkpointing. A fault before the first commit can exhaust the default fail-on-missing policy.

## Delivery guarantees

Every request has a UUID, job ID, validated parameters, creation time, rank and trigger. Supply a stable UUID with `--command-id` for retryable fault submission. A process lock serializes publishers. Rank zero moves a pending file into claimed and synchronizes directories before broadcasting the operation. A permanent claim prevents replay after a rollback. Completed or failed records include time and result. For SIGKILL the acknowledgement describes dispatch. The agent's exit log is independent evidence.

Destructive faults have at-most-once dispatch. A claimed stop is an idempotent request. The next elastic generation honors it again if the stopping group crashes. An explicit manual resume starts a new launch and ignores older stop claims. A crash after the durable claim but before the effect can leave an unresolved command. There is no transaction joining a filesystem record to a process signal. Inspect the timeline before issuing a new ID. One command runs per boundary. Stop can overtake older pending work, and commands submitted near the endpoint can remain pending. Use separate IDs for intentional repeat injections.
