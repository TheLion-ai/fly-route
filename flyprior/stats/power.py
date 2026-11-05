"""Minimum detectable difference (SPEC section 13): two-sided, normal approximation, two
groups of n seeds. mdd(0.4, 8) is about 0.56 points; mdd(0.4, 5) about 0.71."""

import math

from scipy.stats import norm


def mdd(sd: float, n: int = 8, alpha: float = 0.05, power: float = 0.8) -> float:
    return (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd * math.sqrt(2 / n)


def pooled_sd(a, b) -> float:
    import numpy as np

    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(
        math.sqrt(
            (a.var(ddof=1) * (a.size - 1) + b.var(ddof=1) * (b.size - 1)) / (a.size + b.size - 2)
        )
    )
