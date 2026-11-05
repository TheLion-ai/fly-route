"""Input-group barcodes, effective number of input channels, and pathway classes.

Reimplements the visual-input barcodes of Hoeller et al. (reiserlab/visualpathways at
23f6ac1): `src/setup_data/s3_effconn.py` trims ``inprop`` to forward-directed edges
(`flow.trim_inprop_by_flow`, layer difference strictly between 0 and 20) and sums
``A^1 + ... + A^10`` (`compute_lat_flow_sum`, i.e. connectome_interpreter
`compress_paths` plus `add_first_n_matrices`); `utils/core_data.py::grouped_effweight`
sums that effective weight over the neurons of each input cell type and takes the median
over the neurons of each output cell type; the barcode is the result normalized to sum to
one (`utils/ol_data.py::_compute_hierarchical_clustering`), and the effective number of
inputs is exp(Shannon entropy) of the barcode (`utils/figure_helpers.py`).

Conventions
-----------
As in `flow.py`: sparse matrices with ``W[source, target]`` (row = source), node
metadata as numpy arrays, every tunable an explicit argument. Effective weights are
returned as dense arrays with one row per input group and one column per node; barcodes
have one row per unit (node, or cell type after `flow.group_median`) and one column per
input group.

Differences from SPEC.md section 11.3
-------------------------------------
1. Trimming keeps edges with ``min_diff < layer[target] - layer[source] < max_diff``,
   default (0, 20) as in their code; SPEC says "edges labelled feedforward", which is
   ``min_diff=0.5`` (the flow margin). Theirs is the default.
2. The effective weight is propagated exactly from one seed vector per input group.
   Theirs forms every neuron-to-neuron power ``A^k`` and drops entries at or below 1e-6
   before summing over input neurons; the two differ by less than 1e-6 per dropped entry.
3. The number of steps D is an argument: 10 in their code; SPEC sets it to the network
   depth in modules.
4. Pathway classes: they cut the Ward tree at a fraction (0.19 to 0.21) of the largest
   merge distance, which gave nine classes; we cut at k clusters (SPEC section 20
   item 20, k = 9).
"""

import numpy as np
import scipy.cluster.hierarchy as sch
import scipy.sparse as sp

from flyprior.connectome.flow import N_STEPS

EFFWEIGHT_STEPS = 10
"""Path lengths summed on the connectome (`compute_lat_flow_sum(step_number=10)`)."""


def trim_feedforward(
    W: sp.spmatrix,
    node_layer: np.ndarray,
    min_diff: float = 0.0,
    max_diff: float = float(N_STEPS),
) -> sp.csr_matrix:
    """Keep the edges u -> v with ``min_diff < layer[v] - layer[u] < max_diff`` (strict).

    Edges touching a node with a NaN layer are dropped.
    """
    coo = sp.coo_matrix(W)
    node_layer = np.asarray(node_layer, dtype=np.float64)
    diff = node_layer[coo.col] - node_layer[coo.row]
    with np.errstate(invalid="ignore"):
        keep = (diff > min_diff) & (diff < max_diff)
    return sp.csr_matrix(
        (coo.data[keep], (coo.row[keep], coo.col[keep])), shape=W.shape, dtype=coo.dtype
    )


def effective_weight(
    P_trim: sp.spmatrix,
    input_nodes: np.ndarray,
    input_groups: np.ndarray,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum over path lengths 1..n_steps of the weight from each input group to every node.

    ``E[g, v] = sum_{k=1}^{n_steps} sum_{i in group g} (P_trim^k)[i, v]``, i.e. propagation
    seeded with weight 1 on each input node and summed within its group. `input_nodes`
    are node indices and `input_groups` their group labels (same length). Returns
    ``(labels, E)`` with labels the sorted unique groups and E of shape (n_groups, N).
    Stops early once no weight is left to propagate, which on a DAG (a trimmed graph) is
    exact: passing the node count as n_steps sums over all forward paths.
    """
    input_nodes = np.asarray(input_nodes, dtype=np.int64)
    labels, gidx = np.unique(np.asarray(input_groups), return_inverse=True)
    n = P_trim.shape[0]
    X = np.zeros((labels.size, n))
    np.add.at(X, (gidx, input_nodes), 1.0)
    PT = sp.csr_matrix(P_trim).T.tocsr()
    E = np.zeros_like(X)
    for _ in range(n_steps):
        X = (PT @ X.T).T
        if not X.any():
            break
        E += X
    return labels, E


def barcodes(E: np.ndarray) -> np.ndarray:
    """Normalize effective weights to a barcode per unit (rows sum to one).

    Takes E with shape (n_groups, n_units), as `effective_weight` returns it, and gives
    shape (n_units, n_groups). Units with no input weight get a row of NaN.
    """
    B = np.asarray(E, dtype=np.float64).T
    total = B.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, B / total, np.nan)


def effective_channels(B: np.ndarray) -> np.ndarray:
    """exp(Shannon entropy in nats) of each barcode row; NaN rows give NaN.

    One for a unit fed by a single group, n_groups for a uniform barcode.
    """
    B = np.asarray(B, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(B > 0, B * np.log(B), 0.0)
    H = -plogp.sum(axis=1)
    H[np.isnan(B).any(axis=1)] = np.nan
    return np.exp(H)


def pathway_classes(B: np.ndarray, k: int = 9) -> np.ndarray:
    """Ward clustering of barcode rows into at most k classes, labels 1..k.

    Euclidean Ward linkage (scipy), cut with ``criterion="maxclust"``. Rows must be
    finite; drop units without a barcode first.
    """
    B = np.asarray(B, dtype=np.float64)
    if not np.isfinite(B).all():
        raise ValueError("barcodes contain NaN; drop units without input first")
    return sch.fcluster(sch.linkage(B, method="ward"), t=k, criterion="maxclust")
