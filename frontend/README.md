# ResilientML console

The console uses the training service for every experiment, metric, checkpoint and command. The worker drawing on the home page explains rank responsibilities. Open a run to see reported worker state.

## Local development

Use one FastAPI worker on Linux or WSL2. Start in the repository root with the project's Python environment active and PyTorch installed. The first training run needs access to the Tiny Shakespeare corpus or a previously cached copy in `$RML_HOME/data-cache/input.txt`.

```bash
python -m pip install -e '.[api]'
export RML_ORIGINS=http://127.0.0.1:5173,http://localhost:5173
python -m uvicorn resilientml.api.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers --ws-max-size 4096
```

In a second terminal, use the Node version in `.nvmrc`.

```bash
cd frontend
nvm use
npm ci
npm run dev -- --strictPort
```

Open [the console](http://127.0.0.1:5173). The Vite server proxies HTTP and WebSocket requests to port 8000. To change the backend address, set `RML_API` in the Vite shell. If the browser origin changes, include its exact URL in the service's `RML_ORIGINS`.

Set `RML_TOKEN` on the backend to protect writes. Use the key icon to enter that token in the console. Reloading the tab clears it. Keep secrets out of the frontend environment and bundle. With an empty token the API accepts unauthenticated writes. Keep the demo on loopback.

## Using the console

Choose **Guided demo** for a walkthrough with two local CPU workers. Launching and injecting a fault each require an explicit action. The guide waits for real metrics, a published checkpoint, restoration and a successful update. **Exit guide** leaves training running. **Stop training** requests a controlled shutdown.

1. Select **Training**, choose a profile and launch a run. The CPU demonstration gives more time to inspect the group. Quick run supports CUDA when the service enables it.
2. Inspect the monitor and worker list. Request a checkpoint and wait for publication.
3. Open **Faults** to review the affected rank and confirm an injection. A receipt acknowledges dispatch. Check the event stream for the outcome.
4. Open **Recovery** to compare generations. The service publishes final loss and recomputation totals when training ends. **History** reopens retained runs.

The stream resumes after the last accepted sequence. The monitor keeps 2,000 samples per rank and 500 events in memory. Repeated optimizer steps retain their generation. Browse older indexed events and metrics using the record history on the recovery page.

History filters all retained jobs before pagination. Completed runs use the recorded final step. An asterisk marks a target from the build's workload YAML because the service does not publish the resolved target for each run. When deploying custom profiles, set `RML_CONFIGS` to the same absolute configuration directory for the frontend build and API. An unavailable target or summary field displays as a dash. Recovery counts include successful attempts. The latency column uses the last successful attempt.

## Verification

Run these commands from `frontend`. Browser tests need a running API and console.

```bash
npm test
npm run build
npx playwright install --with-deps chromium
npm run e2e
```

The default browser suite checks navigation and layout. The following opt-in tests start real CPU jobs and crash a worker. Use a disposable service with a separate `RML_HOME`, two available CPU workers and no operator token on loopback. Run one test at a time.

```bash
# Exercise the stop control after recovery.
RML_E2E=1 npm run e2e

# Let the quick profile finish after recovery.
RML_E2E=1 RML_COMPLETE=1 npm run e2e
```

Both scenarios interrupt history replay to exercise cursor recovery. Set `CONSOLE_URL` to test another local console port. Regenerate `src/api.generated.ts` with `npm run contract` against the service on port 8000 after an OpenAPI change.

Run `RML_GUIDE_E2E=1 npm run e2e -- tests/refinement.spec.ts` to exercise the walkthrough with a real CPU restart. The separate deadline test requires a fresh, empty, disposable service started with `RML_RUNTIME=1`. Run `RML_DEADLINE_E2E=1 npm run e2e -- tests/refinement.spec.ts --grep "deadline failure"` to verify empty history and the resulting failed job. Restore the normal timeout before running other training tests.

### Single-GPU verification

Use a CUDA-enabled PyTorch installation. With the Python environment active, run the following from the repository root to start a separate loopback service. The GPU extra provides optional NVML telemetry.

```bash
python -m pip install -e '.[api,gpu]'
export RML_HOME="$(mktemp -d)" RML_GPU=true
export RML_ORIGINS=http://127.0.0.1:5173
python -m uvicorn resilientml.api.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers --ws-max-size 4096
```

With the console running at the allowed origin, select **Training → Quick run → CUDA → 1 worker**. The service selects FP16 for this profile. The **Workers** view reports allocator memory and the step of the latest available utilization reading in the current generation.

To automate the check, run the following from `frontend` against the disposable service with no operator token. The browser launches two real 300-step jobs. The second deliberately crashes rank 0 after a checkpoint and checks recovery.

```bash
RML_GPU_E2E=1 npm run e2e -- tests/gpu.spec.ts
```

## Deployment

Serve `dist/` at the origin root with an HTML fallback for client routes. Proxy `/api/v1/` and WebSocket upgrades on `/ws/v1/` to the service before applying the fallback. Restrict the origin, require authentication at the proxy for reads and streams, and terminate TLS there. Only expose the service to trusted operators.

The interactive worker illustration uses the Hairline kernel distributed with its license in `public/`.
