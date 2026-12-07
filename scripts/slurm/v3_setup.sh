#!/usr/bin/env bash
# One-time FlyPrior v3 setup on the Athena login node (installs deps & caches v3 datasets on $SCRATCH).
# Usage:
#   cd ~/fly-route && bash scripts/slurm/v3_setup.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_DIR"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
uv sync --locked

mkdir -p results/logs/slurm results/v3
uv run --frozen python scripts/download_data_v3.py
uv run --frozen python -m flyprior.budget.v3_match
echo "v3 setup done"
