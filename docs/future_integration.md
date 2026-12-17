# Local control interface

A future backend can run the blocking supervisor in a dedicated local process and consume files independently. Keep its working directory stable. To obtain the job identifier before starting, construct TrainingSupervisor and read its root.name. The normal CLI prints the identifier. The following functions live in resilientml.orchestration.control.

| Function | Contract |
|---|---|
| launch_job(config) | Acquire the lease, run to termination, return the summary |
| get_job_status(job_id) | Latest lifecycle state with generation and last observed step |
| list_workers(job_id) | Heartbeats from the current generation with computed age |
| get_metrics(job_id), get_events(job_id) | UTC-ordered rank streams including previous generations |
| list_checkpoints(job_id) | Latest-first retained manifest entries |
| inject_fault(job_id, fault_spec, command_id=None) | Validate and enqueue a one-time operation |
| request_checkpoint(job_id), stop_job(job_id) | Return a command UUID for asynchronous acknowledgement |

For a timeline, tail complete JSONL records, deduplicate by event ID, and display worker rank, generation and step. Rank −1 denotes the supervisor and −2 the command publisher. For curves, preserve rolled-back points and distinguish replayed steps. Read command results by UUID and show claimed without completion as unresolved. Display absent GPU measurements as unavailable. Treat terminal summary publication separately from the status transition.

A service would need authentication, per-job authorization, trusted preset selection, resource limits and isolation before accepting external requests. Keep OS paths, process IDs and arbitrary code out of the command interface. No server is implemented here.
