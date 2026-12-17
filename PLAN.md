# ResilientML implementation plan

Work through these gates in order. Record executed checks and limitations in IMPLEMENTATION_STATUS.md. Keep CPU runs small and use real forward and backward passes.

1. Package, typed YAML profiles, validation and experiment records. Load all profiles.
2. Verified corpus cache, deterministic windows and causal GPT. Test shapes, alignment and causality.
3. Single worker optimizer, AMP and evaluation. Check learning on controlled text.
4. Add Gloo/NCCL DDP, sharding and accumulation. Run two CPU processes.
5. Atomic immutable checkpoints, integrity, retention and deterministic replay. Compare full CPU state.
6. Exercise TorchElastic group restart and missing checkpoint policies.
7. Statistical and numerical gates, heartbeat and latency monitoring. Test coordinated decisions.
8. Durable one-shot commands. Exercise failure and interruption paths.
9. Supervisor, timeout, cancellation, CLI and Python controls. Test live process management.
10. Metrics, calibration, benchmark scenarios and reports. Inspect actual outputs.
11. Scripts, Kaggle notebook, documentation, final suite, hardware caveats and verification report.
