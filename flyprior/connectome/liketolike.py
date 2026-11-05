"""Like-to-like wiring: do units with similar barcodes connect more strongly?

SPEC.md section 11.4; visualpathways has no counterpart, so this follows SPEC. For every
edge u -> v of the graph (the feedforward-trimmed, normalized graph) whose endpoints both
have a barcode, regress the edge weight on the cosine similarity of the two barcodes.
Report the OLS slope and Pearson r with a percentile bootstrap CI over edges. Control:
permute the weights among edges that share a (source block, target block) pair, e.g.
(source module, target module), and recompute r; repeat `n_shuffle` times.

Conventions as in `flow.py`: ``W[source, target]`` (row = source); barcodes have one row
per node (NaN rows for nodes without one); block labels are a numpy array over nodes. The
verdict (SPEC: real r positive, CI above zero and above the control's 97.5th percentile)
belongs to `flyprior.stats.verdict`; this module only returns the numbers.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class LikeToLike:
    n_edges: int
    slope: float
    intercept: float
    r: float
    r_ci: tuple[float, float]
    control_r: np.ndarray
    control_q975: float


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    xm, ym = x - x.mean(), y - y.mean()
    denom = np.sqrt((xm @ xm) * (ym @ ym))
    return float(xm @ ym / denom) if denom > 0 else float("nan")


def edge_similarity(
    W: sp.spmatrix, B: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(source, target, weight, cosine similarity of barcodes) over edges with barcodes."""
    coo = sp.coo_matrix(W)
    B = np.asarray(B, dtype=np.float64)
    norm = np.linalg.norm(B, axis=1)
    has = np.isfinite(B).all(axis=1) & (norm > 0)
    keep = has[coo.row] & has[coo.col]
    u, v, w = coo.row[keep], coo.col[keep], coo.data[keep].astype(np.float64)
    Bn = np.divide(B, norm[:, None], out=np.zeros_like(B), where=has[:, None])
    sim = np.einsum("ij,ij->i", Bn[u], Bn[v])
    return u, v, w, sim


def like_to_like(
    W: sp.spmatrix,
    B: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 1000,
    n_shuffle: int = 200,
    ci: float = 0.95,
    seed: int = 0,
) -> LikeToLike:
    """Edge weight against barcode similarity, with bootstrap CI and block-shuffle control.

    `blocks` labels every node (e.g. its module); weights are permuted only among edges
    with the same (blocks[source], blocks[target]). `seed` drives a numpy Generator used
    for both the bootstrap and the shuffles.
    """
    u, v, y, x = edge_similarity(W, B)
    n = x.size
    if n < 3:
        raise ValueError(f"need at least 3 edges with barcodes, got {n}")
    rng = np.random.default_rng(seed)

    r = _pearson(x, y)
    vx = np.var(x)
    slope = float(np.cov(x, y, bias=True)[0, 1] / vx) if vx > 0 else float("nan")
    intercept = float(y.mean() - slope * x.mean())

    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = _pearson(x[idx], y[idx])
    alpha = (1.0 - ci) / 2.0
    r_ci = tuple(float(q) for q in np.nanquantile(boot, [alpha, 1.0 - alpha]))

    _, bcode = np.unique(np.asarray(blocks), return_inverse=True)
    pair = bcode[u].astype(np.int64) * (bcode.max() + 1) + bcode[v]
    base = np.argsort(pair, kind="stable")
    control = np.empty(n_shuffle)
    y_shuffled = np.empty_like(y)
    for s in range(n_shuffle):
        # Sort by block pair with random tie-breaks: a permutation within every pair.
        perm = np.lexsort((rng.random(n), pair))
        y_shuffled[base] = y[perm]
        control[s] = _pearson(x, y_shuffled)

    return LikeToLike(
        n_edges=int(n),
        slope=slope,
        intercept=intercept,
        r=r,
        r_ci=r_ci,
        control_r=control,
        control_q975=float(np.nanquantile(control, 0.975)),
    )
