#!/usr/bin/env bash
# Stage 1 Pilot Gate (~$2-3 USD on RTX 3090 / RTX 4090, seeds 100, 101 + per-arm LR sweep).
# Safe to re-run: finished runs are skipped automatically (--skip-completed).
# Usage: bash scripts/runpod/stage1_pilot.sh [extra args for stage1_pilot.py]
set -euo pipefail

cd "$(dirname "$0")/../.."
# shellcheck source=env.sh
source "scripts/runpod/env.sh"

mkdir -p results/logs/runpod
echo "=== Stage 1 Pilot Gate (seeds 100, 101) started at $(date -u '+%Y-%m-%d %H:%M UTC') ==="
uv run --frozen python scripts/runpod/stage1_pilot.py --device cuda "$@"
echo "=== Stage 1 Pilot Gate finished at $(date -u '+%Y-%m-%d %H:%M UTC') ==="
echo "Review results/v3/stage1_gate_report.md, then freeze with:"
echo "  uv run --frozen python scripts/freeze_v3.py"
