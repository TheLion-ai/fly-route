#!/usr/bin/env bash
# Principle C v3 revised end-to-end RunPod runner (clean isolation in results/v3_c_rev).
#
# Modes:
#   pilot    -> Stage 1 LR sweep + orthogonal band_drop check on pilot seeds 100,101 (~2.1 GPU-h)
#   confirm  -> Freeze hypotheses_v3_C_rev.lock (if absent) + Stage 2 seeds 0..7 (~6.2 GPU-h)
#   all      -> Stage 1 pilot -> Gate report -> Freeze lock -> Stage 2 confirm (~8.4 GPU-h)
#
# Usage:
#   bash scripts/runpod/run_c_rev.sh pilot
#   bash scripts/runpod/run_c_rev.sh confirm
#   bash scripts/runpod/run_c_rev.sh all
set -euo pipefail

MODE="${1:-all}"
shift || true

cd "$(dirname "$0")/../.."
# shellcheck source=env.sh
source "scripts/runpod/env.sh"

BASE_DIR="${C_REV_BASE_DIR:-results/v3_c_rev}"
LOCK_TAG="${C_REV_LOCK_TAG:-rev}"
LOCK_FILE="hypotheses_v3_C_${LOCK_TAG}.lock"

mkdir -p "${BASE_DIR}" results/logs/runpod

case "${MODE}" in
    pilot)
        echo "=== [C-rev Stage 1 Pilot] seeds 100,101 -> ${BASE_DIR} ==="
        uv run --frozen python scripts/runpod/stage1_pilot.py \
            --device cuda \
            --blocks C1,C2 \
            --base-dir "${BASE_DIR}" \
            "$@"
        ;;
    confirm)
        if [ ! -f "${LOCK_FILE}" ]; then
            echo "=== Freezing Family C revision lock -> ${LOCK_FILE} ==="
            uv run --frozen python scripts/freeze_v3.py --family C --tag "${LOCK_TAG}"
        fi
        echo "=== [C-rev Stage 2 Confirm] seeds 0..7 -> ${BASE_DIR} ==="
        uv run --frozen python scripts/runpod/stage2_confirm.py \
            --device cuda \
            --steps C1,C2 \
            --base-dir "${BASE_DIR}" \
            --lock-path "${LOCK_FILE}" \
            --stats-alternative greater \
            "$@"
        ;;
    all)
        "$0" pilot "$@"
        "$0" confirm "$@"
        ;;
    *)
        echo "Usage: bash scripts/runpod/run_c_rev.sh {pilot|confirm|all} [extra args]" >&2
        exit 1
        ;;
esac
