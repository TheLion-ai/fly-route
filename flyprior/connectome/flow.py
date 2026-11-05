"""Fractional layers from the one-parameter flow model, and the FF/lateral/FB split.

This reimplements the flow model of Hoeller et al. as their code runs it, not as SPEC.md
section 11.2 paraphrases it. Their pipeline (reiserlab/visualpathways at 23f6ac1,
`src/setup_data/flow.py`) calls `connectome_interpreter.find_instance_flow` (commit
623f86f), which calls `navis.models.BayesianTraversalModel` (artxz fork, commit 93de9af)
with the traversal function `linear_activation_p(w, min_w=0, max_w=theta)`. Edge classes
follow `utils/ol_data.py::_compute_directedness` and the Fig. 2d totals in
`make_figures/paper_figures.py`.

Conventions
-----------
- Graphs are scipy sparse matrices with ``W[source, target]``: row = presynaptic (source)
  node, column = postsynaptic (target) node. Any sparse format is accepted.
- `inprop(W)` divides each column by its absolute sum, so every node's incoming weights sum
  to one in absolute value. Signs are kept; the flow itself needs a non-negative graph.
- Seeds and masks are integer index arrays or boolean arrays over nodes. Group labels (cell
  types, modules) are numpy arrays of length N.
- Every tunable is an explicit argument. Module defaults are the values in Hoeller's code.

The model
---------
``P[u, v] = min(1, inprop[u, v] / theta)`` is the probability that an active u activates v
in one step. ``c_v(t)`` is the probability that v has been activated by step t. Seeds have
``c = 1`` at every step; every other node starts at 0 and, for t = 0 .. n_steps - 1::

    q_v(t)   = 1 - prod_u (1 - c_u(t) * P[u, v])   # some active input fires at step t
    c_v(t+1) = 1 - (1 - c_v(t)) * (1 - q_v(t))      # activated by step t + 1

An active node keeps trying at every step (independent repeated trials); this is the fixed
point navis' Bayesian traversal converges to, computed here forward in time. The layer of
v is its hitting time ``sum_t t * (c_v(t) - c_v(t-1))``, not divided by ``c_v(n_steps)``;
a non-seed node whose hitting time is below 0.1 is unreached and gets layer n_steps.

Differences from SPEC.md section 11.2 (theirs is followed in every case)
------------------------------------------------------------------------
1. ``c`` is cumulative: v's own earlier activation carries over, and active inputs keep
   firing. SPEC's ``a_v(t)`` has no memory and takes positive increments.
2. The hitting time is not normalized by the reached mass; SPEC divides by sum_t f_v(t).
3. The horizon is fixed at 20 steps (their ``N_FLOW``), not "change below 1e-6 or 64
   steps". We also stop when no node changes by more than ``tol`` in one step, which
   changes no layer by more than about ``n_steps * tol``.
4. Unreached nodes (hitting time below 0.1, not seeds) get layer ``n_steps``.
5. On the connectome, layers are per neuron and a cell type's layer is the median over its
   neurons (`group_median`); edges are classified with the type-level layers.
6. The paper's FF/lateral/FB share weighs neuron-to-neuron edges by raw synapse count,
   over edges whose source is an optic-lobe neuron. `class_shares` sums whatever matrix it
   is given, so the network side can pass the normalized graph as SPEC asks.
7. Their theta is a fixed 0.1, the "T4 saturation at 10% of input"; their code has no
   bisection. `calibrate_theta` is our addition for networks (SPEC section 20 item 13).
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp

N_STEPS = 20
"""Flow horizon in steps (visualpathways ``config.N_FLOW``)."""

UNREACHED_BELOW = 0.1
"""A non-seed node with a hitting time below this counts as unreached."""

MARGIN = 0.5
"""Layer difference separating feedforward, lateral and feedback (``hit_diff_thre``)."""

FF, LAT, FB = 1, 0, -1
CLASS_NAMES = {FF: "ff", LAT: "lat", FB: "fb"}

_EDGE_CHUNK = 1 << 22


def as_mask(nodes: np.ndarray, n: int) -> np.ndarray:
    """Boolean mask over n nodes from a boolean mask or an index array."""
    nodes = np.asarray(nodes)
    if nodes.dtype == bool:
        if nodes.shape != (n,):
            raise ValueError(f"mask has shape {nodes.shape}, expected ({n},)")
        return nodes
    mask = np.zeros(n, dtype=bool)
    mask[nodes.astype(np.int64)] = True
    return mask


def inprop(W: sp.spmatrix) -> sp.csr_matrix:
    """Divide each column of W by its absolute sum (each node's input sums to one).

    Columns with no input stay zero. Signs are kept.
    """
    W = sp.csc_matrix(W, dtype=np.float64)
    total = np.asarray(abs(W).sum(axis=0)).ravel()
    scale = np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)
    return sp.csr_matrix(W @ sp.diags(scale))


def traversal_edges(P: sp.spmatrix, theta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(source, target, probability) of every edge, with probability min(1, P / theta)."""
    if theta <= 0:
        raise ValueError(f"theta must be positive, got {theta}")
    coo = sp.coo_matrix(P)
    if coo.nnz and coo.data.min() < 0:
        raise ValueError("the flow model needs a non-negative graph; pass abs(W)")
    prob = np.clip(coo.data.astype(np.float64) / theta, 0.0, 1.0)
    keep = prob > 0
    return coo.row[keep].astype(np.int64), coo.col[keep].astype(np.int64), prob[keep]


def activation_cmf(
    P: sp.spmatrix,
    seeds: np.ndarray,
    theta: float,
    n_steps: int = N_STEPS,
    tol: float = 1e-6,
) -> np.ndarray:
    """Probability that each node has been activated by step t, shape (N, n_steps + 1)."""
    n = P.shape[0]
    if P.shape != (n, n):
        raise ValueError(f"P must be square, got {P.shape}")
    seed = as_mask(seeds, n)
    src, tgt, prob = traversal_edges(P, theta)
    c = np.zeros((n_steps + 1, n))
    c[:, seed] = 1.0
    for t in range(n_steps):
        # log prod_u (1 - c_u(t) P[u, v]) per target v, in edge chunks to bound memory.
        log_none = np.zeros(n)
        for i in range(0, src.size, _EDGE_CHUNK):
            x = c[t, src[i : i + _EDGE_CHUNK]] * prob[i : i + _EDGE_CHUNK]
            with np.errstate(divide="ignore"):
                log_none += np.bincount(tgt[i : i + _EDGE_CHUNK], np.log1p(-x), minlength=n)
        nxt = 1.0 - (1.0 - c[t]) * np.exp(log_none)
        nxt[seed] = 1.0
        c[t + 1] = nxt
        if np.max(np.abs(nxt - c[t])) < tol:
            c[t + 2 :] = nxt
            break
    return c.T


def hitting_time(cmf: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Mean first-activation step per node from its CMF, as connectome_interpreter does.

    Not normalized by the reached mass; non-seed nodes below `UNREACHED_BELOW` get the
    horizon (number of steps).
    """
    n, width = cmf.shape
    ht = np.diff(cmf, axis=1) @ np.arange(1, width, dtype=np.float64)
    ht[(ht < UNREACHED_BELOW) & ~as_mask(seeds, n)] = width - 1
    return ht


def flow_layers(
    P: sp.spmatrix,
    seeds: np.ndarray,
    theta: float,
    n_steps: int = N_STEPS,
    tol: float = 1e-6,
) -> np.ndarray:
    """Fractional layer (hitting time) of every node; seeds are layer 0.

    P is the input-normalized graph (`inprop`), non-negative, ``P[source, target]``.
    """
    return hitting_time(activation_cmf(P, seeds, theta, n_steps, tol), seeds)


def group_median(values: np.ndarray, groups: np.ndarray) -> pd.Series | pd.DataFrame:
    """Median of per-node values within each group label (rows = nodes).

    Returns a Series for 1-d values, a DataFrame (groups x columns) for 2-d values.
    Broadcast back to nodes with ``result.reindex(groups).to_numpy()``.
    """
    values = np.asarray(values)
    frame = pd.Series(values) if values.ndim == 1 else pd.DataFrame(values)
    return frame.groupby(np.asarray(groups)).median()


def calibrate_theta(
    P: sp.spmatrix,
    seeds: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    target: float,
    lo: float = 1e-3,
    hi: float = 1.0,
    rtol: float = 1e-4,
    max_iter: int = 100,
    n_steps: int = N_STEPS,
    tol: float = 1e-6,
    ftol: float = 0.0,
) -> float:
    """Bisect theta in log space so that ``statistic(flow_layers(...)) == target``.

    `statistic` maps the per-node layers to a number and must be non-decreasing in theta
    on [lo, hi] (a larger theta lowers every traversal probability). For networks it is
    the mean layer of a node set, with target 1.0 (SPEC section 20 item 13). Returns the
    largest theta (to within rtol) with ``statistic <= target + ftol``, so a flat stretch
    at the target resolves to its upper end. Raises ValueError if [lo, hi] does not
    bracket it.
    """

    def excess(theta: float) -> float:
        return statistic(flow_layers(P, seeds, theta, n_steps, tol)) - target - ftol

    f_lo, f_hi = excess(lo), excess(hi)
    if not (f_lo <= 0 <= f_hi):
        raise ValueError(
            f"target {target} not bracketed on theta in [{lo}, {hi}]: "
            f"statistic - target = {f_lo:.4g} at lo, {f_hi:.4g} at hi"
        )
    for _ in range(max_iter):
        if hi / lo <= 1 + rtol:
            break
        mid = float(np.sqrt(lo * hi))
        if excess(mid) <= 0:
            lo = mid
        else:
            hi = mid
    return lo


def edge_classes(
    W: sp.spmatrix, node_layer: np.ndarray, margin: float = MARGIN
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(source, target, weight, class) for every stored edge of W.

    Class is FF if ``layer[target] - layer[source] > margin``, FB if below ``-margin``,
    LAT otherwise. Edges touching a node with a NaN layer are dropped.
    """
    coo = sp.coo_matrix(W)
    node_layer = np.asarray(node_layer, dtype=np.float64)
    diff = node_layer[coo.col] - node_layer[coo.row]
    ok = np.isfinite(diff)
    cls = np.where(diff > margin, FF, np.where(diff < -margin, FB, LAT)).astype(np.int8)
    return coo.row[ok], coo.col[ok], coo.data[ok], cls[ok]


def _per_class(W, node_layer, margin, source_mask):
    rows, _, w, cls = edge_classes(W, node_layer, margin)
    if source_mask is not None:
        keep = as_mask(source_mask, W.shape[0])[rows]
        w, cls = w[keep], cls[keep]
    return w, cls


def class_shares(
    W: sp.spmatrix,
    node_layer: np.ndarray,
    margin: float = MARGIN,
    source_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Share of total absolute weight on feedforward, lateral and feedback edges.

    Optionally restricted to edges whose source is in `source_mask`.
    Returns ``{"ff": .., "lat": .., "fb": ..}`` summing to one.
    """
    w, cls = _per_class(W, node_layer, margin, source_mask)
    w = np.abs(w)
    total = w.sum()
    return {name: float(w[cls == c].sum() / total) for c, name in CLASS_NAMES.items()}


def inhibitory_fractions(
    W_signed: sp.spmatrix,
    node_layer: np.ndarray,
    margin: float = MARGIN,
    source_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Per class, the share of its absolute weight carried by negative edges.

    W_signed holds signed weights (e.g. normalized weight times the sign of the kernel
    sum). A class with no weight gives NaN.
    """
    w, cls = _per_class(W_signed, node_layer, margin, source_mask)
    out = {}
    for c, name in CLASS_NAMES.items():
        wc = w[cls == c]
        total = np.abs(wc).sum()
        out[name] = float(np.abs(wc[wc < 0]).sum() / total) if total > 0 else float("nan")
    return out
