#!/usr/bin/env bash
# Stage 2 Confirmation Grid (seeds 0..7) in priority order: C1+C2 -> A1+A2 -> B1 -> B2.
# Requires hypotheses_v3.lock (`uv run --frozen python scripts/freeze_v3.py`) and Stage 1 LRs.
# Usage: bash scripts/runpod/stage2_confirm.sh [extra args for stage2_confirm.py]
set -euo pipefail

cd "$(dirname "$0")/../.."
# shellcheck source=env.sh
source "scripts/runpod/env.sh"

if [ ! -f "hypotheses_v3.lock" ] && ! compgen -G "hypotheses_v3_*.lock" >/dev/null; then
    echo "ERROR: No hypotheses_v3*.lock file exists!" >&2
    echo "Review results/v3/stage1_gate_report.md first, then run:" >&2
    echo "  uv run --frozen python scripts/freeze_v3.py [--family C]" >&2
    exit 1
fi

mkdir -p results/logs/runpod
echo "=== Stage 2 Confirmation (seeds 0..7) started at $(date -u '+%Y-%m-%d %H:%M UTC') ==="
uv run --frozen python scripts/runpod/stage2_confirm.py --device cuda "$@"
echo "=== Stage 2 Confirmation finished at $(date -u '+%Y-%m-%d %H:%M UTC') ==="
