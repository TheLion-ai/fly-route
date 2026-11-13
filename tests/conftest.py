"""Shared fixtures. `fake_data` builds a small synthetic $FLYPRIOR_DATA: array caches, split
files and EuroSAT band stats in the real layout, so loaders and the training loop run on CPU."""

import json

import numpy as np
import pytest

from flyprior.data.datasets import CIFAR100C, cache_path
from flyprior.data.splits import write_split
from flyprior.util import freeze

SHAPES = {  # name: (pool size, channels, side, classes)
    "cifar100": (120, 3, 32, 100),
    "tiny_imagenet": (100, 3, 64, 200),
    "oxford_pet": (60, 3, 64, 37),
    "eurosat": (60, 13, 64, 10),
}


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    # Runs on synthetic data use shortened configs; they are not checked against the real lock.
    monkeypatch.setattr(freeze, "LOCK", tmp_path / "frozen.lock")
    rng = np.random.default_rng(0)
    for name, (n, c, s, k) in SHAPES.items():
        dtype = np.float16 if name == "eurosat" else np.uint8
        hi = 3000 if name == "eurosat" else 255
        x = rng.integers(0, hi, (n, c, s, s)).astype(dtype)
        y = rng.integers(0, k, n)
        cache_path(name, "x", tmp_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path(name, "x", tmp_path), x)
        np.save(cache_path(name, "y", tmp_path), y)
        if name == "oxford_pet":
            np.save(cache_path(name, "mask", tmp_path), rng.integers(0, 3, (n, s, s)))
        a, b = int(n * 0.6), int(n * 0.8)
        write_split(
            name,
            {"train": list(range(a)), "val": list(range(a, b)), "test": list(range(b, n))},
            tmp_path,
        )
    (tmp_path / "eurosat").mkdir()
    (tmp_path / "eurosat" / "band_stats.json").write_text(
        json.dumps({"mean": [1500.0] * 13, "std": [800.0] * 13})
    )
    c100c = tmp_path / "CIFAR-100-C"
    c100c.mkdir()
    for name in CIFAR100C:
        np.save(c100c / f"{name}.npy", rng.integers(0, 255, (50, 32, 32, 3)).astype(np.uint8))
    np.save(c100c / "labels.npy", rng.integers(0, 100, 50))
    monkeypatch.setenv("FLYPRIOR_DATA", str(tmp_path))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    return tmp_path
