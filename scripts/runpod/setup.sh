#!/usr/bin/env bash
# Bootstrap a RunPod 24 GB CUDA pod (RTX 3090 / RTX 4090) for FlyPrior v3.
# Usage: bash scripts/runpod/setup.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
# shellcheck source=env.sh
source "scripts/runpod/env.sh"

echo "=== FlyPrior v3 RunPod Setup ==="
echo "Repo:          $(pwd)"
echo "FLYPRIOR_DATA: ${FLYPRIOR_DATA}"
echo "VENV:          ${UV_PROJECT_ENVIRONMENT}"

mkdir -p "${FLYPRIOR_DATA}" "${UV_CACHE_DIR}" "${TORCH_HOME}" "${HF_HOME}" results/logs/runpod

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

echo "--- Disk space ---"
df -h . "${FLYPRIOR_DATA}" || df -h .

echo "--- GPU check ---"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "--- Syncing Python environment (uv sync --frozen) ---"
uv sync --frozen

echo "--- Verifying CUDA & bfloat16 autocast ---"
uv run --frozen python -c '
import torch
assert torch.cuda.is_available(), "CUDA is not available!"
name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
bf16 = torch.cuda.is_bf16_supported()
print(f"GPU: {name} | VRAM: {vram_gb:.2f} GB | bfloat16 supported: {bf16}")
assert bf16, "bfloat16 autocast not supported on this GPU!"
'

echo "--- Verifying v3 model budgets (14/14 arms) ---"
uv run --frozen python -m flyprior.budget.v3_match

echo "--- Downloading & caching all v3 datasets (including cifar100c) ---"
uv run --frozen python scripts/download_data_v3.py \
    --root "${FLYPRIOR_DATA}" \
    --datasets cifar100 cifar100c tiny_imagenet ade20k m_eurosat m_bigearthnet

echo "--- Final disk usage ---"
du -sh "${FLYPRIOR_DATA}/cache/v3" || true
echo ""
echo "Setup complete! Next step (Stage 1 Pilot Gate, ~\$2-3 USD):"
echo "  nohup bash scripts/runpod/stage1_pilot.sh > results/logs/runpod/stage1.log 2>&1 &"
