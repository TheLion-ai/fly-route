"""Statistical inference for FlyPrior v3: paired bootstrap, MDD, and Holm-Bonferroni."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from flyprior.stats.bootstrap import diff
from flyprior.stats.power import mdd, pooled_sd
from flyprior.train.tracker import V3_ROOT, load_manifest


def holm_bonferroni(
    p_values: list[float], alpha: float = 0.05, family_size: int | None = None
) -> list[dict[str, Any]]:
    """Apply Holm-Bonferroni step-down adjustment within a hypothesis family.

    `family_size` is the number of contrasts in the family when some have no p-value yet; those
    count as the largest, so the adjustment is never weaker than for the complete family.
    """
    if not p_values:
        return []
    m = family_size or len(p_values)
    if m < len(p_values):
        raise ValueError(f"family_size={m} is smaller than the {len(p_values)} p-values")
    order = np.argsort(p_values)
    adj = np.empty(len(p_values), dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[int(idx)] * (m - rank))
        running_max = max(running_max, val)
        adj[int(idx)] = running_max
    return [
        {"p_raw": float(p_values[i]), "p_holm": float(adj[i]), "reject": bool(adj[i] <= alpha)}
        for i in range(len(p_values))
    ]


def paired_bootstrap_test(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Paired bootstrap difference (a - b), 95% CI, 80% MDD, and paired sign-flip p-value."""
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"Unsupported alternative {alternative!r}")
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Aligned seed arrays differ in shape: {arr_a.shape} vs {arr_b.shape}")
    mean_diff, ci = diff(arr_a, arr_b, paired=True, n=n_boot, seed=seed, ci=0.95)
    sd = pooled_sd(arr_a, arr_b)
    md = mdd(sd, n=len(arr_a)) if len(arr_a) > 0 and sd > 0 else 0.0

    # Paired sign-flip permutation p-value (exact for n <= 12, Monte Carlo otherwise)
    d = arr_a - arr_b
    n = len(d)
    obs_raw = float(d.mean())
    obs = abs(obs_raw)
    if n <= 12:
        signs = np.array(
            [1 if (mask >> i) & 1 else -1 for mask in range(1 << n) for i in range(n)],
            dtype=np.float64,
        ).reshape(1 << n, n)
        signed_means = (signs * d[None, :]).mean(axis=1)
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((-1.0, 1.0), size=(n_boot, n))
        signed_means = (signs * d[None, :]).mean(axis=1)

    if alternative == "greater":
        p_val = float((signed_means >= obs_raw - 1e-12).mean())
    else:
        p_val = float((np.abs(signed_means) >= obs - 1e-12).mean())

    return {
        "n": int(n),
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "mean_diff": float(mean_diff),
        "ci95": [float(ci[0]), float(ci[1])],
        "pooled_sd": float(sd),
        "mdd_80": float(md),
        "p_raw": p_val,
        "alternative": alternative,
    }


def evaluate_family(
    grid: str,
    contrasts: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7),
    base_dir: Path = V3_ROOT,
    alternative: str = "two-sided",
) -> list[dict[str, Any]]:
    """Evaluate a family of confirmatory contrasts with Holm-Bonferroni correction."""
    raw_results = []
    for c in contrasts:
        metric = c["metric"]
        alt = c.get("alternative", alternative)
        vals_a = [
            load_manifest(base_dir / grid / c["arm_a"] / f"seed_{s}")["summary"][metric]
            for s in seeds
        ]
        vals_b = [
            load_manifest(base_dir / grid / c["arm_b"] / f"seed_{s}")["summary"][metric]
            for s in seeds
        ]
        res = paired_bootstrap_test(vals_a, vals_b, alternative=alt)
        raw_results.append({**c, **res})
    holm = holm_bonferroni([r["p_raw"] for r in raw_results])
    return [{**r, **h} for r, h in zip(raw_results, holm)]
