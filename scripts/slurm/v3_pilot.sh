#!/usr/bin/env bash
#SBATCH --job-name=flyprior-v3-pilot
#SBATCH --output=results/logs/slurm/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# Usage on Athena (A100):
#   cd ~/fly-route && source scripts/slurm/env.sh
#   sbatch --export=ALL,REGIME=A1,GRID=pilot_a1,ARMS=all,EPOCHS=50 scripts/slurm/v3_pilot.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
export TRACKIO_MODE="${TRACKIO_MODE:-offline}"
export OMP_NUM_THREADS=4

mkdir -p results/logs/slurm
echo "=== v3 pilot regime=${REGIME:-A1} grid=${GRID:-pilot_v3} | $(hostname) $(git rev-parse --short HEAD) ==="

uv run --frozen python scripts/run_v3_pilot.py \
    --grid "${GRID:-pilot_v3}" \
    --regime "${REGIME:-A1}" \
    --arms "${ARMS:-all}" \
    --seeds "${SEEDS:-100,101}" \
    --subset "${SUBSET:-full}" \
    --epochs "${EPOCHS:-50}" \
    --batch-size "${BATCH_SIZE:-128}" \
    ${SWEEP_LR:+--sweep-lr} \
    ${EXTRA_ARGS:-}
