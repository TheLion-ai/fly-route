"""Seeding. The plain seed drives weight init, data order and augmentation; null-arm structure
comes from a separate stream so it never shares random numbers with initialization."""

import os
import random

import numpy as np
import torch

SEEDS = tuple(range(8))


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def structure_rng(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed * 1000 + 7)


def epoch_rng(seed: int, epoch: int, device: str | torch.device = "cpu") -> torch.Generator:
    """Data order and augmentation for one epoch; independent of resume point."""
    return torch.Generator(device=device).manual_seed(seed * 100_003 + epoch)
