#!/usr/bin/env bash
#SBATCH --job-name=flyprior-eval
#SBATCH --output=results/logs/slurm/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# Final evaluation and connectome analysis of the finished runs matching results/runs/$RUNS.json
# (for example RUNS='A-*'): the test set once per run (scripts/evaluate_final.py), then
# scripts/analyze.py. Runs that already have the field are skipped, so re-submitting continues.
#
#   cd ~/fly-route && source scripts/slurm/env.sh
#   sbatch -J flyprior-eval-A --export=ALL,RUNS='A-*' scripts/slurm/evaluate.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
echo "=== evaluate $RUNS | $(hostname) gpu $CUDA_VISIBLE_DEVICES $(git rev-parse --short HEAD) ==="

has() { python3 -c "import json, sys; sys.exit(0 if json.load(open('$1')).get('$2') else 1)"; }
status=0
for f in results/runs/$RUNS.json; do
    has "$f" test || uv run --frozen python scripts/evaluate_final.py --run "$f" || status=1
    has "$f" connectome || uv run --frozen python scripts/analyze.py --run "$f" || status=1
done
exit $status
