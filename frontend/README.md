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

Open [the console](http://127.0.0.1:5173). Leave `VITE_API_URL` unset or blank for the Vite HTTP and WebSocket proxy to port 8000. To change the proxy target, set `RML_API` in the Vite shell. A nonempty `VITE_API_URL` bypasses the proxy. If the browser origin changes, include its exact URL in the service's `RML_ORIGINS`.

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

The default browser suite checks navigation and layout. The following opt-in tests start real CPU jobs and crash a worker. Use a disposable service with a separate `RML_HOME`, two available CPU workers and no operator token on loopback. Leave `VITE_API_URL` blank and verify the proxy points at that disposable service before running any training tests. Run one test at a time.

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

## Cloudflare Pages and Lightning AI

### Configure the two origins

Use the public HTTPS base URL of the FastAPI service on Lightning, including a gateway path prefix only if required. For example, `VITE_API_URL=https://training.example.org` produces `https://training.example.org/api/v1/ready` and `wss://training.example.org/ws/v1/jobs/<id>?after=0`. The console supplies the versioned paths and the current replay cursor. HTTP maps to WS for local testing. A Pages site needs HTTPS and WSS.

Set only the public URL in the frontend build. For a local override, copy `.env.example` to `.env.local` and edit it. Restart Vite or rebuild after a change. [Vite embeds public configuration in browser code](https://vite.dev/guide/env-and-mode). Never include credentials in the URL, a `VITE_*` variable, or the static build environment.

On **Lightning**, keep a strong, nonempty `RML_TOKEN` in the service's secret environment. Set the exact browser origin before starting the existing API process. For a Pages project served at `https://reselientml.pages.dev`, use

```bash
export RML_ORIGINS='https://reselientml.pages.dev'
```

Replace the example with the assigned Pages origin. To allow a second trusted site, use a comma-separated list such as `https://reselientml.pages.dev,https://console.example.org`. Include scheme, hostname and any nondefault port. Omit paths and trailing slashes. The API rejects `*` and does not expand wildcard subdomains. Prefer a separate backend for previews. Add an exact preview origin only if trusted. Restart the single FastAPI worker after changing its environment, when no training is active.

The existing middleware allows GET and POST with `Authorization` and `Content-Type` and handles OPTIONS preflight. WebSockets check the browser's HTTPS `Origin` against the same list. Ensure the Lightning endpoint passes OPTIONS, Authorization, Origin and WebSocket upgrades through. A studio UI, login redirect or cookie-only sharing link cannot serve as this API URL.

### Build and publish

For [Pages Git integration](https://developers.cloudflare.com/pages/configuration/build-configuration/), select `feature/frontend` once the deployment changes are on that branch. Set these values for production. Configure previews separately.

| Setting | Value |
| --- | --- |
| Root directory | `frontend` relative to the Git repository |
| Build command | `npm run build` |
| Output directory | `dist` |
| [Node version](https://developers.cloudflare.com/pages/configuration/build-image/) | `NODE_VERSION=22.24.0` matching `.nvmrc` |
| Public build variable | `VITE_API_URL=https://training.example.org` with the real Lightning base URL |

Keep the repository's `configs/` beside `frontend/` so Vite can read the workload step counts. Publish only `frontend/dist/` at the site root. [Pages serves the SPA entry point](https://developers.cloudflare.com/pages/configuration/serving-pages/) for deep links when there is no root `404.html`. No catch-all redirect is required. Pages does not run the Vite proxy. If using a same-origin gateway instead, leave the URL blank and route `/api/v1/*` and `/ws/v1/*` to the gateway before the SPA fallback.

Alternatively, use [Direct Upload](https://developers.cloudflare.com/pages/get-started/direct-upload/) with [Wrangler](https://developers.cloudflare.com/workers/wrangler/commands/pages/). A Direct Upload project cannot later switch to Git integration. Run from the repository root after replacing the example URL and project name. The final command publishes the current build to production.

```bash
cd frontend
nvm use
npm ci
npm test
export VITE_API_URL='https://training.example.org'
npm run build
npx wrangler@latest login
# Once for a new Direct Upload project only
npx wrangler@latest pages project create reselientml --production-branch feature/frontend
npx wrangler@latest pages deploy dist --project-name reselientml --branch feature/frontend
```

### Check the live deployment

Use the real site origin and the same backend base URL used for the build, without a trailing slash.

```bash
SITE='https://reselientml.pages.dev'
curl -i -H "Origin: $SITE" "$VITE_API_URL/api/v1/ready"
curl -i -X OPTIONS "$VITE_API_URL/api/v1/jobs" \
  -H "Origin: $SITE" -H 'Access-Control-Request-Method: POST' \
  -H 'Access-Control-Request-Headers: authorization,content-type'
```

Expect HTTP 200, readiness JSON on the first request and `Access-Control-Allow-Origin` matching the site on both. Reload `/history` directly, open a retained run and inspect the browser's Network panel for a WSS upgrade and real frames. During a live run, interrupt the connection briefly and verify the next `after` matches the last accepted sequence.

### Access for public visitors

FastAPI checks the bearer token on POST when configured. GET and WebSocket data are readable without it. CORS restricts browser access only. An empty `RML_TOKEN` permits unauthenticated writes. Keep it set. Trusted operators can enter the token via the key icon on a trusted console. It stays in tab memory and goes only in the POST Authorization header. Never give visitors this token.

For anonymous viewing, expose only sanitized runs from an isolated demo service. Keep private telemetry and operator access behind an authenticated gateway. For interactive anonymous use, add a server-side gateway first. This static build does not provide visitor authorization.

- Restrict direct backend access to the gateway. Store the upstream token in a [Worker secret](https://developers.cloudflare.com/workers/configuration/secrets/). Strip incoming credentials and add the bearer token only to authorized upstream requests.
- Issue short-lived Secure, HttpOnly, SameSite sessions. Validate origin and CSRF protection, enforce rate and compute limits, and verify any [Turnstile challenges server-side](https://developers.cloudflare.com/turnstile/get-started/server-side-validation/).
- Allow only bounded CPU demo workloads and approved commands. Enforce job ownership across reads, streams and writes. Preserve WebSocket upgrades and the `after` cursor. Deny all other routes.

## Illustration license

The interactive worker illustration uses the Hairline kernel distributed with its license in `public/`.
