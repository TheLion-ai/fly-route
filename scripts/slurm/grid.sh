#!/usr/bin/env bash
#SBATCH --job-name=flyprior-grid
#SBATCH --output=results/logs/slurm/%x_%j.out
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# The grid of principle $P (every arm x seeds 0-7): one job holding several GPUs, one training
# run per GPU through the run queue. Finished runs are skipped and interrupted ones resume from
# their checkpoint, so re-submitting continues the grid. Two jobs of one principle would start
# the same runs, so a job waits while another job of the same name is running. With the A100
# partition full, the same script runs as a chain of 1 h single-GPU jobs:
#   sbatch -p plgrid-now --time=01:00:00 --gres=gpu:1 --cpus-per-task=4 --mem=32G -J ... (as below)
#
#   cd ~/fly-route && source scripts/slurm/env.sh
#   sbatch -J flyprior-grid-A --export=ALL,P=A scripts/slurm/grid.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
export OMP_NUM_THREADS=4

while [ "$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t R | wc -l)" -gt 1 ]; do sleep 60; done
echo "=== grid $P | $(hostname) gpus $CUDA_VISIBLE_DEVICES $(git rev-parse --short HEAD) ==="
uv run --frozen python scripts/check_frozen.py
uv run --frozen python scripts/run_grid.py --principle "$P" --gpus "$CUDA_VISIBLE_DEVICES"
