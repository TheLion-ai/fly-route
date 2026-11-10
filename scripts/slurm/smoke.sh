#!/usr/bin/env bash
#SBATCH --job-name=flyprior-smoke
#SBATCH --output=results/logs/slurm/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# The 6 to 7 Nov smoke block (SPEC section 19) on one GPU: the one-epoch smoke run of every arm
# at seed 0, then the gate-share sweep of A-fly (20 epochs per share). One job, so only one
# process writes results/summary/smoke.json. Records go to results/smoke/.
#
#   cd ~/fly-route && source scripts/slurm/env.sh && sbatch scripts/slurm/smoke.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
echo "=== $(hostname) gpu $CUDA_VISIBLE_DEVICES $(git rev-parse --short HEAD) ==="

status=0
for p in A B C; do
    uv run --frozen python scripts/smoke.py --principle "$p" --gpus "$CUDA_VISIBLE_DEVICES" || status=1
done
uv run --frozen python scripts/smoke.py --principle A --gate_share 0.50,0.69,0.85 \
    --gpus "$CUDA_VISIBLE_DEVICES" || status=1
exit $status
