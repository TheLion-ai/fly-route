"""Causal XAI and virtual neurophysiology probes (SPEC_v3.md Section 5).

Connects directly to V3RunTracker (`units.parquet` and `xai_probes.npz`):
1. Polar roses (DSI / OSI) across 24 directions x ON/OFF x 2 speeds.
2. Signed 2D gradient ERF(t) across t=1..T, init vs trained, plus causal inh/exc ablation.
3. R(t) time-course decomposition (FF, Lat, FB_exc, FB_inh) & Entropy/Stable Rank (r_ent, r_stable).
4. FRI & Weber contrast c50; Size Tuning in B; Functional IG barcodes, 5x5 synergy & max-flow in C.
5. Weight init-vs-trained correlation and cross-seed UMAP cell-type clustering.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from torch import nn

from flyprior.models.v3.principle_a import FlyLatticeA
from flyprior.models.v3.principle_a_flex import FlexRecurrentA
from flyprior.models.v3.principle_b import GradualMultiResB, SegModelV3
from flyprior.models.v3.principle_c import SwitchboardC
from flyprior.probes.stimuli import (
    bar_stimuli,
    canonical_panel,
    compute_fri_and_c50,
    flash_and_contrast_stimuli,
    mazurek_indices,
    size_tuning_disks,
)


def effective_rank(activations: torch.Tensor, eps: float = 1e-12) -> tuple[float, float]:
    """Compute (Entropy Effective Rank r_ent, Stable Rank r_stable) of activation matrix (N, C)."""
    m = activations.detach().float()
    if m.dim() > 2:
        m = m.mean(dim=tuple(range(2, m.dim())))
    m = m - m.mean(dim=0, keepdim=True)
    if m.shape[0] < 2 or m.shape[1] < 1:
        return 1.0, 1.0
    s = torch.linalg.svdvals(m)
    s2 = s.pow(2)
    total = s2.sum().item()
    if total <= eps:
        return 1.0, 1.0
    p = (s2 / total).clamp(min=eps)
    r_ent = float(math.exp(-(p * torch.log(p)).sum().item()))
    r_stable = float(total / max(s2[0].item(), eps))
    return r_ent, r_stable


def erf_radius(erf_2d: np.ndarray, mass: float = 0.95) -> float:
    """Effective radius sqrt(area / pi) from absolute gradient mass of a 2D signed ERF map."""
    m = np.sort(np.abs(np.asarray(erf_2d, dtype=np.float64)).ravel())[::-1]
    total = m.sum()
    if total <= 0:
        return 0.0
    pixels = int(np.searchsorted(np.cumsum(m), mass * total) + 1)
    return float(math.sqrt(pixels / math.pi))


def _crop_center(arr: np.ndarray, window: int) -> np.ndarray:
    h, w = arr.shape[-2], arr.shape[-1]
    pad_h = max(0, window - h)
    pad_w = max(0, window - w)
    if pad_h > 0 or pad_w > 0:
        arr = np.pad(
            arr,
            ((0, 0), (pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2))
            if arr.ndim == 3
            else ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
        )
        h, w = arr.shape[-2], arr.shape[-1]
    y0 = (h - window) // 2
    x0 = (w - window) // 2
    return arr[..., y0 : y0 + window, x0 : x0 + window]


def signed_erf_2d(
    model: nn.Module,
    images: torch.Tensor,
    *,
    window: int = 33,
    steps: int = 4,
    ablate_fb: str | None = None,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Compute signed 2D gradient ERF (d y_center / d x) averaged over `images`.

    For FlyLatticeA, returns shape `(steps, window, window)` across t=1..steps.
    For feedforward models, returns shape `(1, window, window)`.
    """
    model.eval()
    dev = torch.device(device)
    xb = images[:32].to(dev).float()

    if isinstance(model, FlyLatticeA):
        old_ablate = model.ablate_fb
        model.ablate_fb = ablate_fb
        maps = []
        try:
            for t in range(1, steps + 1):
                captured: dict[str, torch.Tensor] = {}

                def _cap(_m, _i, out, store=captured):
                    store["h"] = out

                handle = model.L_ff[0].extra.register_forward_hook(_cap)
                try:
                    x_in = xb.detach().clone().requires_grad_(True)
                    _ = model.forward_all_steps(x_in, steps=t)
                    act = captured["h"]
                    cy, cx = act.shape[-2] // 2, act.shape[-1] // 2
                    target = act[:, :, cy, cx].mean(dim=1).sum()
                    (grad,) = torch.autograd.grad(target, x_in)
                    g2d = grad.mean(dim=(0, 1)).detach().cpu().numpy()
                    maps.append(_crop_center(g2d, window))
                finally:
                    handle.remove()
        finally:
            model.ablate_fb = old_ablate
        return np.stack(maps, axis=0).astype(np.float32)

    if isinstance(model, FlexRecurrentA):
        # Target is the L1 state h^1_t, read graph-attached from the trace (`h_live`), so the
        # gradient reaches x_in through every step 1..t, with feedback ablated if requested.
        old_ablate, old_trace = model.ablate_fb, model.trace
        model.ablate_fb = ablate_fb
        maps = []
        try:
            for t in range(1, steps + 1):
                model.trace = {}
                x_in = xb.detach().clone().requires_grad_(True)
                _ = model.forward_all_steps(x_in, steps=t)
                live = model.trace["h_live"]
                act = live[(max(tk for tk, li in live if li == 0), 0)]
                cy, cx = act.shape[-2] // 2, act.shape[-1] // 2
                target = act[:, :, cy, cx].mean(dim=1).sum()
                (grad,) = torch.autograd.grad(target, x_in)
                g2d = grad.mean(dim=(0, 1)).detach().cpu().numpy()
                maps.append(_crop_center(g2d, window))
        finally:
            model.ablate_fb, model.trace = old_ablate, old_trace
        return np.stack(maps, axis=0).astype(np.float32)

    x_in = xb.detach().clone().requires_grad_(True)
    out = model(x_in)
    if out.dim() == 4:
        cy, cx = out.shape[-2] // 2, out.shape[-1] // 2
        target = out[:, :, cy, cx].mean(dim=1).sum()
    else:
        target = out.max(dim=1).values.sum()
    (grad,) = torch.autograd.grad(target, x_in)
    g2d = grad.mean(dim=(0, 1)).detach().cpu().numpy()
    return _crop_center(g2d, window)[None, ...].astype(np.float32)


def _extract_unit_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Extract spatial-mean feature vector `(B, U)` of the main representation layer."""
    if isinstance(model, (FlyLatticeA, FlexRecurrentA)):
        model.trace = {}
        with torch.no_grad():
            if x.dim() == 5:
                model.forward_all_steps(x)
                t_last = x.shape[1] - 1
            else:
                model.forward_all_steps(x)
                t_last = model.timesteps - 1
        feats = [
            model.trace["h_states"][(t_last, li)].mean(dim=(2, 3))
            for li in range(model.core_layers)
        ]
        model.trace = None
        return torch.cat(feats, dim=1)

    if isinstance(model, SegModelV3):
        model = model.backbone
    if isinstance(model, GradualMultiResB):
        with torch.no_grad():
            if x.dim() == 5:
                x = x[:, -1]
            return torch.cat([g.mean(dim=(2, 3)) for g in model.groups(x)], dim=1)
    if hasattr(model, "features"):
        with torch.no_grad():
            if x.dim() == 5:
                x = x[:, -1]
            feats = model.features(x)
            if isinstance(feats, list):
                return torch.cat(feats, dim=1)
            return feats.mean(dim=(2, 3)) if feats.dim() == 4 else feats
    with torch.no_grad():
        if x.dim() == 5:
            x = x[:, -1]
        return model(x)


def measure_dsi_osi(
    model: nn.Module,
    *,
    size: int = 32,
    in_ch: int = 3,
    steps: int = 4,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute polar roses `(U, 24, 2, 2)` and `(dsi, osi, pref_angle)` per unit."""
    model.eval()
    dev = torch.device(device)
    fast = bar_stimuli(size=size, in_ch=in_ch, n_dirs=24, steps=steps, speed=1.0).to(dev)
    slow = bar_stimuli(
        size=size, in_ch=in_ch, n_dirs=24, steps=steps, speed=0.1, orthogonal_surround=True
    ).to(dev)

    roses = []
    for stim in (fast, slow):
        pol_list = []
        for p in range(2):
            x_seq = stim[p] if isinstance(model, (FlyLatticeA, FlexRecurrentA)) else stim[p, :, -1]
            feats = _extract_unit_features(model, x_seq).cpu().numpy()  # (24, U)
            pol_list.append(feats.T)  # (U, 24)
        roses.append(np.stack(pol_list, axis=-1))  # (U, 24, 2)

    polar = np.stack(roses, axis=-1).astype(np.float32)  # (U, 24, 2_pol, 2_speed)
    n_u = polar.shape[0]
    dsi = np.zeros(n_u, dtype=np.float32)
    osi = np.zeros(n_u, dtype=np.float32)
    pref = np.zeros(n_u, dtype=np.float32)

    for u in range(n_u):
        d_val, _, p_val = mazurek_indices(polar[u, :, 0, 0])  # fast ON bar for DSI
        _, o_val, _ = mazurek_indices(polar[u, :, 0, 1])  # quasi-static ON bar for OSI
        dsi[u], osi[u], pref[u] = d_val, o_val, p_val

    return polar, dsi, osi, pref


def measure_r_traces(
    model: nn.Module,
    *,
    size: int = 32,
    in_ch: int = 3,
    steps: int = 4,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, list[float], list[float]]:
    """Record R(t) amplitude traces `(64, T, stage, 3)` [FF, Lat, FB] and (r_ent, r_stable)."""
    dev = torch.device(device)
    panel = canonical_panel(size=size, in_ch=in_ch, n_total=64).to(dev)
    model.eval()

    if not isinstance(model, (FlyLatticeA, FlexRecurrentA)):
        feats = _extract_unit_features(model, panel)
        r_e, r_s = effective_rank(feats)
        traces = np.zeros((64, 1, 1, 3), dtype=np.float32)
        traces[:, 0, 0, 0] = feats.abs().mean(dim=1).cpu().numpy()
        return traces, [r_e], [r_s]

    T = model.timesteps
    K = model.core_layers
    traces = np.zeros((64, T, K, 3), dtype=np.float32)
    r_ents, r_stables = [], []

    model.trace = {}
    with torch.no_grad():
        model.forward_all_steps(panel, steps=T)

    for t, li, val in model.trace.get("ff_norm", []):
        if t < T and li < K:
            traces[:, t, li, 0] = val
    for t, li, val in model.trace.get("lat_delta", []):
        if t < T and li < K:
            traces[:, t, li, 1] = val
    for t, li, val in model.trace.get("fb_delta", []):
        if t < T and li < K:
            traces[:, t, li, 2] = val

    for t in range(T):
        acts = torch.cat(
            [model.trace["h_states"][(t, li)].mean(dim=(2, 3)) for li in range(K)], dim=1
        )
        re, rs = effective_rank(acts)
        r_ents.append(re)
        r_stables.append(rs)

    model.trace = None
    return traces, r_ents, r_stables


def measure_fri_c50(
    model: nn.Module,
    *,
    size: int = 32,
    in_ch: int = 3,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    dev = torch.device(device)
    contrasts = (0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
    f_on, f_off, ramp = flash_and_contrast_stimuli(size=size, in_ch=in_ch, contrasts=contrasts)
    r_on = _extract_unit_features(model, f_on.to(dev)).squeeze(0).cpu().numpy()
    r_off = _extract_unit_features(model, f_off.to(dev)).squeeze(0).cpu().numpy()
    r_ramp = _extract_unit_features(model, ramp.to(dev)).cpu().numpy()
    return compute_fri_and_c50(r_on, r_off, r_ramp, contrasts)


def measure_size_tuning(
    model: nn.Module,
    *,
    size: int = 64,
    in_ch: int = 3,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(size_pref_per_unit, group_by_diameter_matrix)` for B models."""
    diameters = (2, 4, 8, 16, 32, 64)
    disks = size_tuning_disks(size=size, in_ch=in_ch, diameters=diameters).to(device)
    feats = _extract_unit_features(model, disks).cpu().numpy()  # (6, U)
    pref_idx = np.argmax(feats, axis=0)
    size_pref = np.array([diameters[i] for i in pref_idx], dtype=np.float32)

    bb = model.backbone if isinstance(model, SegModelV3) else model
    group_mat = np.zeros((4, len(diameters)), dtype=np.float32)
    if isinstance(bb, GradualMultiResB):
        offset = 0
        for g, w in enumerate(bb.widths):
            group_mat[g] = feats[:, offset : offset + w].mean(axis=1)
            offset += w
    return size_pref, group_mat


@torch.no_grad()
def band_group_synergy(
    model: nn.Module, xb: torch.Tensor, bands: dict[str, list[int]]
) -> tuple[np.ndarray, float]:
    """Pairwise interaction S_ij = R(i+j) - R(i) - R(j) + R(0) of band groups, and R(0).

    R(g) is the mean absolute logit when only the bands of g are kept and the others are zero
    (their mean after normalization). R(0), the response with every band at zero, has to be added
    back: without it a network whose groups do not interact gets -R(0) instead of 0.
    """

    def response(*groups: str) -> float:
        x = torch.zeros_like(xb)
        for g in groups:
            x[:, bands[g]] = xb[:, bands[g]]
        return float(model(x).abs().mean().item())

    names = list(bands)
    zero = response()
    single = [response(g) for g in names]
    synergy = np.zeros((len(names), len(names)), dtype=np.float32)
    for i, gi in enumerate(names):
        for j, gj in enumerate(names):
            if i != j:
                synergy[i, j] = response(gi, gj) - single[i] - single[j] + zero
    return synergy, zero


def measure_spectral_probes(
    model: nn.Module,
    x_sample: torch.Tensor,
    *,
    bands: dict[str, list[int]],
    device: torch.device | str = "cpu",
) -> dict[str, np.ndarray]:
    """Functional Integrated Gradients barcodes, 5x5 synergy matrix, and Stage 3 max-flow."""
    dev = torch.device(device)
    xb = x_sample[:16].to(dev).float()
    group_names = list(bands.keys())
    n_g = len(group_names)
    model.eval()

    # 1. Functional IG with respect to input band groups (16 steps from 0 baseline)
    ig_group = np.zeros((n_g,), dtype=np.float64)
    m_steps = 8
    acc = torch.zeros_like(xb)
    for k in range(1, m_steps + 1):
        alpha = k / m_steps
        xk = (alpha * xb).detach().requires_grad_(True)
        out = model(xk)
        score = out.max(dim=1).values.sum()
        (grad,) = torch.autograd.grad(score, xk)
        acc = acc + grad.detach() / m_steps
    ig_map = (xb * acc).abs().mean(dim=(0, 2, 3)).cpu().numpy()  # (in_ch,)
    for gi, gname in enumerate(group_names):
        ig_group[gi] = float(ig_map[bands[gname]].sum())

    # Per-unit IG attribution against each band group (using SwitchboardC.features if available)
    n_u = _extract_unit_features(model, xb[:2]).shape[1]
    w_ig = np.zeros((n_u, n_g), dtype=np.float32)
    for gi, gname in enumerate(group_names):
        mask = torch.zeros_like(xb[:4])
        mask[:, bands[gname]] = xb[:4, bands[gname]]
        # Per-unit attribution by forward response on isolated band group
        with torch.no_grad():
            f_on = _extract_unit_features(model, mask).abs().mean(dim=0).cpu().numpy()
        w_ig[:, gi] = f_on

    probs = w_ig / np.maximum(w_ig.sum(axis=1, keepdims=True), 1e-8)
    eff_ch_ig = np.exp(-np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)).astype(np.float32)

    # 2. 5x5 pairwise interaction of band groups
    synergy, zero_response = band_group_synergy(model, xb, bands)

    # 3. Stage 3 bottleneck max-flow capacity (Berg et al., 2026)
    max_flow_val = 0.0
    if isinstance(model, SwitchboardC) and len(model.proj) > 0:
        # Graph: source -> mixed senders -> 4 bottleneck nodes -> mixed receivers -> sink
        n_mixed = sum(model.mixed)
        b_ch = 4
        # nodes: 0=source, 1..n_mixed=senders, 1+n_mixed..+b_ch=bottleneck, +n_mixed=recv, last=sink
        n_nodes = 2 + 2 * n_mixed + b_ch
        cap = np.zeros((n_nodes, n_nodes), dtype=np.int64)
        src, snk = 0, n_nodes - 1
        scale = 1000
        for j in range(n_mixed):
            cap[src, 1 + j] = 10_000_000
            cap[1 + n_mixed + b_ch + j, snk] = 10_000_000
        # Sum capacities from Stage 3 proj weights into bottleneck channels
        proj_idx = [idx for idx, m in enumerate(model.mixed) if m]
        for j, m_idx in enumerate(proj_idx):
            w_p = model.proj[0][m_idx].weight.detach().abs().sum(dim=(1, 2, 3)).cpu().numpy()
            for bc in range(b_ch):
                cap[1 + j, 1 + n_mixed + bc] = max(1, int(w_p[bc] * scale))
        for j in range(n_mixed):
            for bc in range(b_ch):
                cap[1 + n_mixed + bc, 1 + n_mixed + b_ch + j] = 100_000
        res = maximum_flow(csr_matrix(cap), src, snk)
        max_flow_val = float(res.flow_value) / scale

    return {
        "W_ig": w_ig,
        "eff_ch_ig": eff_ch_ig,
        "synergy_5x5": synergy,
        "zero_response": np.array([zero_response], dtype=np.float32),
        "max_flow": np.array([max_flow_val], dtype=np.float32),
        "group_ig": ig_group.astype(np.float32),
    }


def _unit_weight_corr(model: nn.Module, init_model: nn.Module) -> np.ndarray:
    """Compute Pearson r(w_init, w_trained) per output channel across main Conv2d layers."""
    corrs = []
    for (_, m_tr), (_, m_in) in zip(model.named_modules(), init_model.named_modules()):
        if isinstance(m_tr, nn.Conv2d) and isinstance(m_in, nn.Conv2d):
            w_t = m_tr.weight.detach().float().flatten(1).cpu().numpy()
            w_i = m_in.weight.detach().float().flatten(1).cpu().numpy()
            for row_t, row_i in zip(w_t, w_i):
                st, si = row_t.std(), row_i.std()
                if st > 1e-8 and si > 1e-8:
                    r = float(np.corrcoef(row_t, row_i)[0, 1])
                else:
                    r = 0.0
                corrs.append(r)
    return np.asarray(corrs, dtype=np.float32)


def run_all_probes(
    model: nn.Module,
    init_model: nn.Module,
    x_val: torch.Tensor,
    *,
    principle: str,
    bands: dict[str, list[int]] | None = None,
    device: torch.device | str = "cpu",
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run the full deterministic XAI probe suite (<10s) and return (units_df, xai_arrays)."""
    dev = torch.device(device)
    model.to(dev).eval()
    init_model.to(dev).eval()

    _, in_ch, h, w = x_val.shape
    size = min(h, w)
    steps = model.timesteps if isinstance(model, (FlyLatticeA, FlexRecurrentA)) else 1

    polar, dsi, osi, pref = measure_dsi_osi(model, size=size, in_ch=in_ch, steps=steps, device=dev)
    fri, c50 = measure_fri_c50(model, size=size, in_ch=in_ch, device=dev)
    r_traces, r_ents, r_stables = measure_r_traces(
        model, size=size, in_ch=in_ch, steps=steps, device=dev
    )
    n_units = len(dsi)

    # Signed ERF maps (init vs trained + causal ablations for A)
    erf_trained = signed_erf_2d(model, x_val, steps=steps, device=dev)
    erf_init = signed_erf_2d(init_model, x_val, steps=steps, device=dev)
    xai: dict[str, np.ndarray] = {
        "polar_roses": polar,
        "R_traces": r_traces,
        "erf_trained": erf_trained,
        "erf_init": erf_init,
        "r_ent": np.asarray(r_ents, dtype=np.float32),
        "r_stable": np.asarray(r_stables, dtype=np.float32),
    }
    if isinstance(model, (FlyLatticeA, FlexRecurrentA)):
        xai["erf_inh_ablated"] = signed_erf_2d(
            model, x_val, steps=steps, ablate_fb="inh", device=dev
        )
        xai["erf_exc_ablated"] = signed_erf_2d(
            model, x_val, steps=steps, ablate_fb="exc", device=dev
        )

    erf_radii = [erf_radius(m) for m in erf_trained]
    while len(erf_radii) < 4:
        erf_radii.append(erf_radii[-1])

    size_pref = np.zeros(n_units, dtype=np.float32)
    if principle == "B":
        size_pref, size_mat = measure_size_tuning(model, size=size, in_ch=in_ch, device=dev)
        xai["size_tuning_groups"] = size_mat

    eff_ch_ig = np.ones(n_units, dtype=np.float32)
    if principle == "C" and bands is not None:
        spec = measure_spectral_probes(model, x_val, bands=bands, device=dev)
        eff_ch_ig = spec["eff_ch_ig"]
        xai.update(spec)

    w_corrs = _unit_weight_corr(model, init_model)
    r_init_tr = (
        w_corrs[:n_units]
        if len(w_corrs) >= n_units
        else np.pad(w_corrs, (0, n_units - len(w_corrs)))
    )

    # Assemble units.parquet schema matching SPEC_v3.md Section 6.2
    df = pd.DataFrame(
        {
            "unit_id": np.arange(n_units, dtype=np.int32),
            "stage": np.zeros(n_units, dtype=np.int32),
            "group": np.zeros(n_units, dtype=np.int32),
            "role": ["core"] * n_units,
            "sign": ["mixed"] * n_units,
            "flow_layer": np.full(n_units, float(steps), dtype=np.float32),
            "eff_ch_w": np.ones(n_units, dtype=np.float32),
            "eff_ch_ig": eff_ch_ig,
            "erf_t1": np.full(n_units, erf_radii[0], dtype=np.float32),
            "erf_t2": np.full(n_units, erf_radii[1], dtype=np.float32),
            "erf_t3": np.full(n_units, erf_radii[2], dtype=np.float32),
            "erf_t4": np.full(n_units, erf_radii[3], dtype=np.float32),
            "DSI": dsi,
            "OSI": osi,
            "pref_angle": pref,
            "FRI": fri,
            "c50": c50,
            "size_pref": size_pref,
            "r_init_trained": r_init_tr.astype(np.float32),
        }
    )
    xai["W_signed"] = r_init_tr.astype(np.float32)
    return df, xai


def cross_seed_umap(unit_tables: list[pd.DataFrame], seed: int = 0) -> np.ndarray:
    """Project unit functional profiles across seeds into 2D UMAP (Lappalainen Fig. 3)."""
    import umap

    merged = pd.concat(unit_tables, ignore_index=True)
    cols = ["DSI", "OSI", "FRI", "c50", "size_pref", "eff_ch_ig", "r_init_trained"]
    x = merged[cols].fillna(0.0).to_numpy(dtype=np.float32)
    x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-6)
    reducer = umap.UMAP(n_components=2, random_state=seed)
    return reducer.fit_transform(x).astype(np.float32)
