#!/usr/bin/env bash
#SBATCH --job-name=flyprior-v3-grid
#SBATCH --output=results/logs/slurm/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
# Confirmation grid for FlyPrior v3 (seeds 0..7) — only run after freezing hypotheses_v3.lock.
# Usage on Athena (A100):
#   cd ~/fly-route && source scripts/slurm/env.sh
#   sbatch --export=ALL,REGIME=A1,GRID=confirm_a1,ARM=A-fly,LR=0.1,EPOCHS=200 scripts/slurm/v3_grid.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
export TRACKIO_MODE="${TRACKIO_MODE:-offline}"
export OMP_NUM_THREADS=4

if [ ! -f hypotheses_v3.lock ]; then
    echo "ERROR: hypotheses_v3.lock missing; confirmation runs (seeds 0..7) require pre-registration lock." >&2
    exit 1
fi

mkdir -p results/logs/slurm
echo "=== v3 confirm grid=${GRID} regime=${REGIME} arm=${ARM} | $(hostname) ==="

for SEED in ${SEEDS:-0 1 2 3 4 5 6 7}; do
    uv run --frozen python -c "
from flyprior.train.v3_trainer import V3TrainConfig, train_v3_run
cfg = V3TrainConfig(
    grid='${GRID}',
    arm='${ARM}',
    seed=${SEED},
    principle='${REGIME:0:1}',
    regime='${REGIME}',
    dataset='${DATASET:-cifar100}',
    subset='${SUBSET:-full}',
    epochs=${EPOCHS:-200},
    batch_size=${BATCH_SIZE:-128},
    lr=${LR:-0.1},
    optimizer='${OPTIMIZER:-sgd}',
    phase='confirm',
)
train_v3_run(cfg)
"
done
