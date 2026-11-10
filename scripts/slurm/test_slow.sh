#!/usr/bin/env bash
#SBATCH --job-name=flyprior-test-slow
#SBATCH --output=results/logs/slurm/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# `task test-slow` on a GPU node: the Hoeller cross-check test and one epoch of every arm.
#
#   cd ~/fly-route && source scripts/slurm/env.sh && sbatch scripts/slurm/test_slow.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
echo "=== $(hostname) gpu $CUDA_VISIBLE_DEVICES $(git rev-parse --short HEAD) ==="
WANDB_MODE=disabled uv run --frozen pytest -m slow -q -rs
