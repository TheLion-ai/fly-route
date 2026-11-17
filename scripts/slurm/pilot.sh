#!/usr/bin/env bash
#SBATCH --job-name=flyprior-pilot
#SBATCH --output=results/logs/slurm/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# Exploratory dev runs after the freeze (docs/decisions.md, 16 Nov): every line of the file $LIST
# is the train.py overrides of one run; $PAR runs share the one GPU (the networks are small).
# All runs carry post_freeze=true, write to results/dev/ and never reach tables. Finished runs
# are skipped and interrupted ones resume, so re-submitting continues the list. Afterwards the
# validation-split proxies (scripts/dev_robustness.py: corruptions for CIFAR-100, band dropout for
# EuroSAT) run on the dev runs and on the records listed in $EXTRA.
#
#   cd ~/fly-route && source scripts/slurm/env.sh
#   sbatch -p plgrid-now --export=ALL,LIST=results/pilot/p1.txt,PAR=8 scripts/slurm/pilot.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
export OMP_NUM_THREADS=2
echo "=== pilot $LIST | $(hostname) gpu $CUDA_VISIBLE_DEVICES $(git rev-parse --short HEAD) ==="
mkdir -p results/logs/pilot

grep -v '^\s*\(#\|$\)' "$LIST" | xargs -P "${PAR:-6}" -L1 bash -c '
    log=results/logs/pilot/$(echo "$*" | md5sum | cut -c1-8).log
    echo "== $*" >> "$log"
    uv run --frozen python scripts/train.py "$@" post_freeze=true >> "$log" 2>&1 || echo "FAILED: $*"' _

todo=()
for f in results/dev/*.json ${EXTRA:-}; do
    [ -f "$f" ] || continue
    out=results/dev_robustness/$(basename "$f")
    [ -f "$out" ] || ! grep -q '"dataset": "\(cifar100\|eurosat\|tiny_imagenet\)"' "$f" || ! grep -q '"finished"' "$f" || todo+=("$f")
done
[ ${#todo[@]} -eq 0 ] || uv run --frozen python scripts/dev_robustness.py "${todo[@]}"
