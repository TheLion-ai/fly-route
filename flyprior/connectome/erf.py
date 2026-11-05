"""Effective receptive fields of the multi-resolution networks (SPEC.md section 11.5).

Gradient-based effective receptive field after Luo et al. (2016), for B-fly and B-shuffle
(`MultiRes`). For each (stage, group): the group's output after that stage's last
exchange is captured with a forward hook; its centre spatial unit, position (H // 2,
W // 2) of the group's map, is averaged over channels; the gradient of that scalar with
respect to the (normalized) input is summed over the images; the absolute value of the sum
is summed over input channels to give a mass per input pixel; the area is the number of
pixels in the smallest set holding `mass` of the total (SPEC section 20 item 14).

Across the 12 (stage, group) cells, log area is correlated (Pearson) with log unit count
(`MultiRes.unit_counts`, channels times positions) and with the stage index (1..3). The
fly values are r = -0.36 and r = 0.30 (B2). Per run this gives one r of each; intervals
across seeds belong to `flyprior.stats`.
"""

import numpy as np
import torch
from scipy.stats import pearsonr

from flyprior.models.principle_b import MultiRes


def area(grad_mass: np.ndarray, mass: float) -> int:
    """Pixels in the smallest set holding `mass` of the total (per-pixel masses, any shape)."""
    m = np.sort(np.asarray(grad_mass, dtype=np.float64).ravel())[::-1]
    total = m.sum()
    if not total > 0:
        raise ValueError("zero gradient mass")
    return int(np.searchsorted(np.cumsum(m), mass * total) + 1)


def stage_outputs(model: MultiRes) -> dict[int, torch.nn.Module]:
    """Stage index (1..3) -> the Exchange closing that stage (its last repetition)."""
    return {s + 1: reps[-1][1] for s, reps in enumerate(model.stages)}


def gradient_maps(model: MultiRes, x: torch.Tensor, batch_size: int = 64) -> dict:
    """(stage, group) -> |sum over images of d(centre unit channel-mean)/d input|, (C, H, W)."""
    model.eval()
    captured: dict[int, list[torch.Tensor]] = {}
    hooks = [
        ex.register_forward_hook(lambda _m, _i, out, s=s: captured.__setitem__(s, out))
        for s, ex in stage_outputs(model).items()
    ]
    sums: dict[tuple[int, int], torch.Tensor] = {}
    try:
        for i in range(0, x.shape[0], batch_size):
            xb = x[i : i + batch_size].detach().float().requires_grad_(True)
            captured.clear()
            model(xb)
            cells = [(s, g) for s in sorted(captured) for g in range(len(captured[s]))]
            for k, (s, g) in enumerate(cells):
                y = captured[s][g]
                unit = y[:, :, y.shape[2] // 2, y.shape[3] // 2].mean(dim=1).sum()
                (grad,) = torch.autograd.grad(unit, xb, retain_graph=k < len(cells) - 1)
                sums[(s, g)] = sums.get((s, g), 0) + grad.sum(dim=0)
    finally:
        for h in hooks:
            h.remove()
    return {cell: g.abs().cpu().numpy() for cell, g in sums.items()}


def erf(model: MultiRes, x: torch.Tensor, mass: float, batch_size: int = 64) -> dict:
    """ERF areas per (stage, group) and their correlations with unit count and stage.

    `x` holds the normalized validation images. Returns the record's ``erf`` entry.
    """
    units = model.unit_counts(input_hw=x.shape[-1])
    maps = gradient_maps(model, x, batch_size)
    cells = [
        {"stage": s, "group": g, "units": int(units[(s, g)]), "area": area(m.sum(axis=0), mass)}
        for (s, g), m in sorted(maps.items())
    ]
    log_area = np.log([c["area"] for c in cells])
    return {
        "mass": mass,
        "n_images": int(x.shape[0]),
        "centre": "position (H // 2, W // 2) of each group's map",
        "cells": cells,
        "r_unit_count": float(pearsonr(np.log([c["units"] for c in cells]), log_area).statistic),
        "r_stage": float(pearsonr([c["stage"] for c in cells], log_area).statistic),
    }
