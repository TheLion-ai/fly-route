#!/usr/bin/env bash
# Athena (Cyfronet, A100-SXM4-40GB) settings for flyprior. Sourced by every job script and on
# the login node. Same grant, partition and storage split as bilateral-vit on Athena: code and
# results in $HOME (10 GiB quota), the venv, data, checkpoints and caches on $SCRATCH, which
# deletes files about 30 days after last access.

# SLURM reads these, so a plain `sbatch` bills the grant (not the user) on the A100 partition.
export SBATCH_ACCOUNT=plgneuroai-gpu-a100
export SBATCH_PARTITION=plgrid-gpu-a100
export SALLOC_ACCOUNT=$SBATCH_ACCOUNT SALLOC_PARTITION=$SBATCH_PARTITION

export PROJECT_DIR="$HOME/fly-route"
_SCR="$SCRATCH/flyprior"
export FLYPRIOR_DATA="$_SCR/data"
export FLYPRIOR_CHECKPOINTS="$_SCR/checkpoints"   # results/checkpoints links here

# uv: Python, wheel cache and the project venv on scratch (torch with its CUDA wheels is ~5 GB).
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$_SCR/cache/uv"
export UV_PYTHON_INSTALL_DIR="$_SCR/cache/uv-python"
export UV_PROJECT_ENVIRONMENT="$_SCR/.venv"

# wandb mirrors metrics only. Team entity as in bilateral-vit; the key stays out of git.
export WANDB_DIR="$_SCR/cache/wandb"
export WANDB_CACHE_DIR="$_SCR/cache/wandb-cache"
export WANDB_ENTITY=thelion-ai
if [ -f "$HOME/.wandb_secrets" ]; then
    source "$HOME/.wandb_secrets"
else
    echo "WARN: ~/.wandb_secrets not found; set WANDB_MODE=offline or add the key" >&2
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$FLYPRIOR_DATA" "$FLYPRIOR_CHECKPOINTS" "$UV_CACHE_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR"
unset _SCR
