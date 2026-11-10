#!/usr/bin/env bash
#SBATCH --job-name=flyprior-sweep
#SBATCH --output=results/logs/slurm/%x_%A_%a.out
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# The shared learning-rate sweep (SPEC section 6.3) for dataset $DS: one single-GPU array task
# per LR of train.lr_grid (array index = grid index), each the fly arm at seed 0 for the full
# schedule. The last task to finish writes the dataset's LR into configs/harness.lr.yaml and
# results/summary/lr_sweep_$DS.json. Re-submitting resumes unfinished runs from checkpoints.
#
#   cd ~/fly-route && source scripts/slurm/env.sh
#   for ds in cifar100 tiny_imagenet eurosat; do
#       sbatch -J flyprior-sweep-$ds --export=ALL,DS=$ds scripts/slurm/sweep.sh; done
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh

echo "=== sweep $DS lr_grid[$SLURM_ARRAY_TASK_ID] | $(hostname) gpu $CUDA_VISIBLE_DEVICES" \
     "$(git rev-parse --short HEAD) ==="
uv run --frozen python scripts/sweep_lr.py --dataset "$DS" --lr_index "$SLURM_ARRAY_TASK_ID" \
    --gpus "$CUDA_VISIBLE_DEVICES"
