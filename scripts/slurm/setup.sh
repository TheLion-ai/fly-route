#!/usr/bin/env bash
# One-time setup on the Athena login node; safe to re-run (every step skips finished work).
#
#   cd ~/fly-route && bash scripts/slurm/setup.sh
#
# Installs uv, builds the venv on $SCRATCH, links results/checkpoints to $SCRATCH, downloads
# the datasets, fetches the Hoeller inputs and writes the EuroSAT band statistics. The band
# groups must come out identical to the committed configs/eurosat_groups.yaml.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_DIR"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
uv sync --locked

mkdir -p results/logs/slurm
[ -e results/checkpoints ] || ln -s "$FLYPRIOR_CHECKPOINTS" results/checkpoints

uv run --frozen python scripts/download_data.py
uv run --frozen python scripts/fetch_hoeller.py
uv run --frozen python scripts/group_eurosat_bands.py
git diff --exit-code configs/eurosat_groups.yaml
echo "setup done"
