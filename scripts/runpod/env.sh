#!/usr/bin/env bash
# Shared environment defaults for FlyPrior v3 on a single-GPU 24 GB RunPod CUDA pod.

if [ -d "/workspace" ] && [ -w "/workspace" ]; then
    _FP_BASE="/workspace"
else
    _FP_BASE="${HOME:-/root}"
fi

export FLYPRIOR_DATA="${FLYPRIOR_DATA:-${_FP_BASE}/flyprior-data}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${_FP_BASE}/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${_FP_BASE}/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${_FP_BASE}/.cache/uv-python}"
export TORCH_HOME="${TORCH_HOME:-${_FP_BASE}/.cache/torch}"
export HF_HOME="${HF_HOME:-${_FP_BASE}/.cache/huggingface}"
export TRACKIO_MODE="${TRACKIO_MODE:-offline}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
