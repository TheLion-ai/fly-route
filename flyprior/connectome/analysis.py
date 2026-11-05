"""Connectome metrics of one trained network: the run record's ``connectome`` entry.

SPEC.md sections 11.2 to 11.5 and 11.7, with the frozen settings of `ConnectomeCfg`
(configs/connectome.yaml). What runs for which arm:

- Every arm: the weight graph (unsigned and signed), theta calibrated so the mean layer of
  the first post-stem block is ``calibration_target_layer``, the FF/lateral/FB share and
  per-class inhibitory fractions, all again at theta times each ``theta_sensitivity``
  factor (A3 reads A-free).
- Principle C arms (several input groups): barcodes on the feedforward-trimmed graph,
  effective channels per block (C2), Ward pathway classes, like-to-like (C3).
- MultiRes arms (B-fly, B-shuffle): effective receptive fields (B2).

Conventions beyond SPEC (each is stated in the output where it matters):

- Shares and inhibitory fractions are over the normalized graph (``inprop``); networks
  have no synapse counts. The fly's 45/43/12 counts synapses. Edges leaving the input
  bands are excluded (the fly matrix has no edges into its seeds' first layer either).
- Layers are per node (channel); there is no grouping into types.
- Flow seeds are the input and stem nodes (`graph.WeightGraph.seeds`); the horizon and
  tolerance are ``flow_max_steps`` and ``flow_tol``. "Mean layer equals the target" is
  read as within ``flow_tol``.
- Barcodes sum over all forward paths of the trimmed graph (longest path, not a fixed
  depth), trimming keeps 0 < layer difference < flow_max_steps with the input bands at
  layer -1, input groups are the EuroSAT band groups; input nodes get no barcode.
- ``eff_channels_by_block`` is a list of floats, stem first, head left out: one point per
  block depth, the mean over the units of the blocks at that depth (one block per depth
  in single-path networks such as C-dense-early; parallel towers are pooled otherwise).
  ``eff_channels_blocks`` names the blocks behind each point.
- Like-to-like shuffles within (source module, target module), with the run seed and the
  default bootstrap of `liketolike.like_to_like` (1000 resamples, 95% interval).
"""

import numpy as np
import torch
from torch import nn

from flyprior.connectome import barcode as bc
from flyprior.connectome import erf as erf_mod
from flyprior.connectome.flow import (
    calibrate_theta,
    class_shares,
    flow_layers,
    inhibitory_fractions,
    inprop,
)
from flyprior.connectome.graph import WeightGraph, build_weight_graph
from flyprior.connectome.liketolike import like_to_like
from flyprior.models.principle_b import MultiRes
from flyprior.util.config import RunCfg

VERSION = 1
THETA_LO, THETA_HI = 1e-4, 1.0
SENSITIVITY_KEYS = {0.5: "half", 2.0: "double"}


def input_groups(cfg: RunCfg) -> dict[str, list[int]]:
    """EuroSAT band groups, or one "rgb" group of three bands."""
    if cfg.dataset == "eurosat":
        return {k: list(v) for k, v in cfg.eurosat["groups"].items()}
    return {"rgb": [0, 1, 2]}


def _by_block(G: WeightGraph, values: np.ndarray) -> list[dict]:
    """Mean of finite per-node values per block, ordered by depth (deepest node of block)."""
    rows = []
    for name in dict.fromkeys(G.block[G.kind != "input"]):
        sel = (G.block == name) & np.isfinite(values)
        if not sel.any():
            continue
        rows.append(
            {
                "block": str(name),
                "stage": int(G.stage[G.block == name].max()),
                "depth": int(G.depth[G.block == name].max()),
                "n_units": int(sel.sum()),
                "mean": float(values[sel].mean()),
            }
        )
    return sorted(rows, key=lambda r: (r["depth"], r["block"]))


def _eff_curve(G: WeightGraph, n_eff: np.ndarray) -> tuple[list[float], list[dict]]:
    """Effective channels over depth: one point per block depth (stem first, head left out),
    the mean over the units of every block at that depth (parallel towers pooled)."""
    blocks = [r for r in _by_block(G, n_eff) if r["block"] != "head"]
    curve, where = [], []
    for depth in sorted({r["depth"] for r in blocks}):
        names = [r["block"] for r in blocks if r["depth"] == depth]
        sel = np.isin(G.block, names) & np.isfinite(n_eff)
        curve.append(float(n_eff[sel].mean()))
        where.append({"depth": depth, "blocks": names, "n_units": int(sel.sum())})
    return curve, where


def _barcode_metrics(G: WeightGraph, P, layers, cc, seed: int) -> dict:
    inputs = G.input_nodes
    # Input bands are pure sources upstream of the stem; the flow puts them at layer 0 only
    # because they are seeds. For trimming they sit at -1, so their edges count as forward.
    layers = layers.copy()
    layers[inputs] = -1.0
    T = bc.trim_feedforward(P, layers, min_diff=0.0, max_diff=float(cc.flow_max_steps))
    labels, E = bc.effective_weight(T, inputs, G.group[inputs], n_steps=G.n_nodes)
    B = bc.barcodes(E)
    B[inputs] = np.nan  # inputs are the groups themselves
    n_eff = bc.effective_channels(B)
    ok = np.isfinite(B).all(axis=1)
    classes = bc.pathway_classes(B[ok], k=cc.ward_k)
    node_class = np.full(G.n_nodes, -1)
    node_class[ok] = classes
    l2l = like_to_like(T, B, G.module, n_shuffle=cc.liketolike_shuffles, seed=seed)
    curve, where = _eff_curve(G, n_eff)
    return {
        "eff_channels_by_block": curve,
        "eff_channels_blocks": where,
        "pathway_classes": {
            "k": cc.ward_k,
            "groups": [str(g) for g in labels],
            "sizes": np.bincount(classes, minlength=cc.ward_k + 1)[1:].tolist(),
            "labels": node_class.tolist(),  # per graph node, -1 = no barcode
        },
        "like_to_like": {
            "r": l2l.r,
            "ci": list(l2l.r_ci),
            "control_p975": l2l.control_q975,
            "control_mean": float(np.mean(l2l.control_r)),
            "slope": l2l.slope,
            "n_edges": l2l.n_edges,
            "blocks": "(source module, target module)",
        },
    }


def _at_theta(G, P, Ps, theta, cc, seed, barcodes: bool) -> dict:
    layers = flow_layers(P, G.seeds, theta, cc.flow_max_steps, cc.flow_tol)
    # Edges leaving the input bands are left out: the fly matrix has no edges from
    # photoreceptors R1-R6 into its seeds either.
    network = G.kind != "input"
    out = {
        "theta": float(theta),
        "calibration_layer": float(layers[G.calibration].mean()),
        "unreached": int((layers >= cc.flow_max_steps).sum()),
        "share": class_shares(P, layers, cc.edge_class_margin, source_mask=network),
        "inhibitory_fraction": {  # null for a class without edges (e.g. fb in A-ff)
            k: None if np.isnan(v) else v
            for k, v in inhibitory_fractions(
                Ps, layers, cc.edge_class_margin, source_mask=network
            ).items()
        },
        "layer_by_block": _by_block(G, layers),
    }
    if barcodes:
        out.update(_barcode_metrics(G, P, layers, cc, seed))
    return out


def analyze(model: nn.Module, cfg: RunCfg, erf_images: torch.Tensor | None = None) -> dict:
    """The ``connectome`` entry for one trained model (eval mode, any device).

    `erf_images` (normalized validation images) are needed for MultiRes models.
    """
    cc = cfg.connectome
    model.eval()
    groups = input_groups(cfg)
    G = build_weight_graph(model, groups, False, cc.identity_edge_weight, cc.fold_batchnorm)
    Gs = build_weight_graph(model, groups, True, cc.identity_edge_weight, cc.fold_batchnorm)
    P, Ps = inprop(G.W), inprop(Gs.W)
    calib = G.calibration
    theta = calibrate_theta(
        P,
        G.seeds,
        lambda layers: float(layers[calib].mean()),
        cc.calibration_target_layer,
        lo=THETA_LO,
        hi=THETA_HI,
        n_steps=cc.flow_max_steps,
        tol=cc.flow_tol,
        ftol=cc.flow_tol,
    )
    barcodes = cfg.principle == "C"
    main = _at_theta(G, P, Ps, theta, cc, cfg.seed, barcodes)
    sensitivity = {
        SENSITIVITY_KEYS.get(f, f"x{f:g}"): _at_theta(G, P, Ps, theta * f, cc, cfg.seed, barcodes)
        for f in cc.theta_sensitivity
    }
    for entry in sensitivity.values():
        entry.get("pathway_classes", {}).pop("labels", None)  # labels at theta only

    erf = None
    if isinstance(model, MultiRes):
        if erf_images is None:
            raise ValueError("MultiRes needs validation images for the ERF")
        erf = erf_mod.erf(model, erf_images, cc.erf_mass)

    return {
        "version": VERSION,
        "graph": {
            "n_nodes": G.n_nodes,
            "n_edges": int(G.W.nnz),
            "n_seeds": int(G.seeds.sum()),
            "n_calibration": int(calib.sum()),
            "input_groups": groups,
            "identity_edge_weight": cc.identity_edge_weight,
            "fold_batchnorm": cc.fold_batchnorm,
            "seeds": "input and stem nodes",
            "calibration": "first post-stem block, hidden and output channels",
        },
        "flow": {
            "n_steps": cc.flow_max_steps,
            "tol": cc.flow_tol,
            "margin": cc.edge_class_margin,
            "target_layer": cc.calibration_target_layer,
            "layers": "per node",
        },
        "share_weight": "normalized graph (inprop), edges leaving input bands excluded",
        "theta": main.pop("theta"),
        **main,
        "theta_sensitivity": sensitivity,
        "eff_channels_by_block": main.get("eff_channels_by_block"),
        "eff_channels_blocks": main.get("eff_channels_blocks"),
        "pathway_classes": main.get("pathway_classes"),
        "like_to_like": main.get("like_to_like"),
        "erf": erf,
    }
