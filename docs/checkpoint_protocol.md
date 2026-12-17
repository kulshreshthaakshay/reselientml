# Checkpoint commit and trust

A checkpoint represents a completed optimizer boundary. Each rank contributes its consumed epoch and batch position, progress counters, detector history, Python, NumPy, CPU and local CUDA RNG state. The group checks progress agreement. Rank zero adds the unwrapped tied model, AdamW, LambdaLR, scaler, resolved configuration, tokenizer, version, world size and experiment ID. Best validation loss is in the progress record. The writer rejects nonfinite state.

1. Serialize in memory. Write a unique temporary file beside its destination, flush it and fsync the descriptor.
2. Compare the SHA-256 digest of the serialized bytes with a read-back of the temporary file. Rename to a unique step-and-UUID payload. Sync the directory when supported.
3. Build a new manifest with the latest generation first. Write, flush, fsync and atomically replace the manifest on the same filesystem, then sync the directory. Manifest membership is the commit point.
4. Only after publication, delete superseded payloads. By default the latest three entries, current best and last final are pinned. Peers wait for rank zero before proceeding. Commit latency covers collection through manifest publication. Deletion and final peer release occur afterward.

A crash before publication leaves an ignored temporary file or unreferenced payload. A crash after publication can leave extra old files. Readers never select by directory sorting. The interruption scenario kills the writer between payload rename and manifest publication. The corruption scenario intentionally damages only the current job's latest payload after verifying an older entry. Restore checks each file's length and SHA-256 before decoding the same bytes. Missing or damaged entries generate events and the reader tries older generations. A configuration mismatch stops restore.

## Trust boundary

Use only runs created in a private, trusted local workspace. Paths must match generated filenames. The CLI requires a retained manifest entry. Deserialization uses PyTorch's restricted weights-only mode and primitive RNG metadata. A hash detects damage but offers no authentication against someone who can replace both manifest and snapshot. Never copy an untrusted run tree into this workspace. A damaged manifest itself requires operator intervention.
