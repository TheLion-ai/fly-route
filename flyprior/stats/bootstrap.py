"""Percentile bootstrap over seeds (SPEC section 13)."""

import numpy as np


def diff(a, b, paired: bool = True, n: int = 10_000, seed: int = 0, ci: float = 0.95):
    """Mean of a - b and its percentile CI. Paired: a[i] and b[i] share seed i."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    if paired:
        if a.shape != b.shape:
            raise ValueError(f"paired arrays differ in shape: {a.shape} vs {b.shape}")
        d = a - b
        boots = d[rng.integers(0, d.size, (n, d.size))].mean(axis=1)
        mean = d.mean()
    else:
        boots = a[rng.integers(0, a.size, (n, a.size))].mean(axis=1) - b[
            rng.integers(0, b.size, (n, b.size))
        ].mean(axis=1)
        mean = a.mean() - b.mean()
    q = (1 - ci) / 2
    return float(mean), (float(np.quantile(boots, q)), float(np.quantile(boots, 1 - q)))


def mean_ci(a, n: int = 10_000, seed: int = 0, ci: float = 0.95):
    """Mean of a and its percentile CI."""
    a = np.asarray(a, float)
    boots = a[np.random.default_rng(seed).integers(0, a.size, (n, a.size))].mean(axis=1)
    q = (1 - ci) / 2
    return float(a.mean()), (float(np.quantile(boots, q)), float(np.quantile(boots, 1 - q)))
