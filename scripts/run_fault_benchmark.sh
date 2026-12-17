#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m resilientml benchmark --config configs/cpu_smoke.yaml --device cpu --world-size 2 "$@"
