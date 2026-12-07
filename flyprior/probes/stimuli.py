"""Synthetic neurophysiology stimuli for FlyPrior v3 XAI probes (SPEC_v3.md Section 5).

Implements:
1. Moving and quasi-static bars (24 directions x ON/OFF) for DSI and OSI polar roses
   (Tschopp Fig. 8-9) plus Mazurek vector selectivity indices.
2. ON/OFF flashes and Weber contrast ramp (c in [0.02, 1.0]) for FRI and c50.
3. Size-tuning disks (diameters 2, 4, 8, 16, 32, 64 px) for Principle B size preference.
4. Canonical 64-stimulus panel (clean, occluded, noise, preferred/null bars) for R(t) and rank.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def bar_stimuli(
    *,
    size: int = 32,
    in_ch: int = 3,
    n_dirs: int = 24,
    steps: int = 4,
    speed: float = 1.0,
    bar_width: float = 3.0,
    bar_length: float = 18.0,
    orthogonal_surround: bool = False,
) -> torch.Tensor:
    """Generate ON (+1) and OFF (-1) moving/rotating bars across `n_dirs` angles.

    Returns tensor of shape `(2, n_dirs, steps, in_ch, size, size)` where dim 0 is (ON=0, OFF=1).
    Fast speed (~1.0 px/step) probes DSI; quasi-static speed (~0.1 px/step) with
    `orthogonal_surround=True` probes two-lobed OSI and center-surround inhibition.
    """
    angles = np.linspace(0, 2 * math.pi, n_dirs, endpoint=False)
    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    out = np.zeros((2, n_dirs, steps, in_ch, size, size), dtype=np.float32)
    half_len = bar_length / 2.0
    half_w = bar_width / 2.0
    center_offset = -(steps - 1) / 2.0 * speed

    for d_idx, theta in enumerate(angles):
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        # Direction of motion perpendicular to bar orientation
        for t in range(steps):
            shift = center_offset + t * speed
            # Parallel & perpendicular coordinates relative to bar center
            para = -sin_t * xx + cos_t * yy
            perp = cos_t * xx + sin_t * yy - shift
            bar = ((np.abs(perp) <= half_w) & (np.abs(para) <= half_len)).astype(np.float32)

            if orthogonal_surround:
                # Orthogonal flanking bars outside center
                ring = (np.abs(para) > half_len + 2.0) & (np.abs(para) <= half_len + 6.0)
                orth = (np.abs(perp) <= half_len * 0.6) & ring
                bar = np.clip(bar + 0.7 * orth.astype(np.float32), 0.0, 1.0)

            for pol_idx, sign in enumerate((1.0, -1.0)):
                out[pol_idx, d_idx, t] = (sign * bar)[None, :, :]

    return torch.from_numpy(out)


def mazurek_indices(responses: np.ndarray) -> tuple[float, float, float]:
    """Compute Mazurek vector DSI, OSI, and preferred angle (degrees) from 24-dir responses.

    Args:
        responses: shape (n_dirs,) non-negative mean responses (rectified if needed).
    Returns:
        (dsi, osi, pref_angle_deg)
    """
    r = np.maximum(np.asarray(responses, dtype=np.float64), 0.0)
    total = r.sum()
    if total <= 1e-12:
        return 0.0, 0.0, 0.0
    angles = np.linspace(0, 2 * np.pi, len(r), endpoint=False)
    vx = np.sum(r * np.cos(angles))
    vy = np.sum(r * np.sin(angles))
    dsi = float(np.hypot(vx, vy) / total)

    ox = np.sum(r * np.cos(2.0 * angles))
    oy = np.sum(r * np.sin(2.0 * angles))
    osi = float(np.hypot(ox, oy) / total)

    pref_deg = float(np.degrees(np.arctan2(vy, vx)) % 360.0)
    return dsi, osi, pref_deg


def flash_and_contrast_stimuli(
    *,
    size: int = 32,
    in_ch: int = 3,
    contrasts: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (flash_on, flash_off, contrast_ramp) tensors.

    - flash_on: (1, in_ch, size, size) value +1.0
    - flash_off: (1, in_ch, size, size) value -1.0
    - contrast_ramp: (len(contrasts), in_ch, size, size) centered grating/disk with contrast c
    """
    flash_on = torch.ones((1, in_ch, size, size), dtype=torch.float32)
    flash_off = -torch.ones((1, in_ch, size, size), dtype=torch.float32)

    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r = np.hypot(xx, yy)
    disk = np.where(r <= size * 0.25, 1.0, -0.5).astype(np.float32)

    ramp = np.stack([np.broadcast_to(c * disk, (in_ch, size, size)) for c in contrasts], axis=0)
    return flash_on, flash_off, torch.from_numpy(ramp.copy())


def compute_fri_and_c50(
    r_on: np.ndarray,
    r_off: np.ndarray,
    r_ramp: np.ndarray,
    contrasts: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-unit Flash Response Index (FRI) and contrast half-saturation c50."""
    denom = np.abs(r_on) + np.abs(r_off) + 1e-8
    fri = (r_on - r_off) / denom

    c_arr = np.asarray(contrasts, dtype=np.float64)
    n_units = r_ramp.shape[1]
    c50 = np.full(n_units, 1.0, dtype=np.float32)
    for u in range(n_units):
        curve = np.maximum(r_ramp[:, u], 0.0)
        peak = curve.max()
        if peak <= 1e-8:
            c50[u] = 1.0
            continue
        target = 0.5 * peak
        idx = int(np.searchsorted(curve, target))
        if idx == 0:
            c50[u] = float(c_arr[0])
        elif idx >= len(c_arr):
            c50[u] = float(c_arr[-1])
        else:
            c0, c1 = c_arr[idx - 1], c_arr[idx]
            y0, y1 = curve[idx - 1], curve[idx]
            frac = (target - y0) / max(y1 - y0, 1e-8)
            c50[u] = float(c0 + frac * (c1 - c0))
    return fri.astype(np.float32), c50


def size_tuning_disks(
    *,
    size: int = 64,
    in_ch: int = 3,
    diameters: tuple[int, ...] = (2, 4, 8, 16, 32, 64),
) -> torch.Tensor:
    """Centered bright disks of given diameters for Principle B size tuning: (N_d, C, H, W)."""
    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    dist = np.hypot(xx, yy)
    out = []
    for d in diameters:
        mask = (dist <= d / 2.0).astype(np.float32)
        out.append(np.broadcast_to(mask, (in_ch, size, size)).copy())
    return torch.from_numpy(np.stack(out, axis=0))


def canonical_panel(
    *,
    size: int = 32,
    in_ch: int = 3,
    n_total: int = 64,
    seed: int = 0,
) -> torch.Tensor:
    """Canonical 64-stimulus panel: 16 clean blobs, 16 occluded blobs, 16 noise, 16 bars."""
    rng = np.random.default_rng(seed)
    n_per = n_total // 4
    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    panel = []

    # 16 clean objects
    for _ in range(n_per):
        cx, cy = rng.uniform(-size * 0.15, size * 0.15, size=2)
        rad = rng.uniform(size * 0.12, size * 0.25)
        img = (np.hypot(xx - cx, yy - cy) <= rad).astype(np.float32)
        panel.append(np.broadcast_to(img, (in_ch, size, size)).copy())

    # 16 occluded objects
    for i in range(n_per):
        img = panel[i].copy()
        x0 = int(rng.integers(0, size // 2))
        y0 = int(rng.integers(0, size // 2))
        img[:, y0 : y0 + size // 3, x0 : x0 + size // 3] = -0.5
        panel.append(img)

    # 16 noise patches
    for _ in range(n_per):
        panel.append(rng.normal(0.0, 0.5, size=(in_ch, size, size)).astype(np.float32))

    # 16 bars (8 pref + 8 null orthogonal)
    bars = bar_stimuli(size=size, in_ch=in_ch, n_dirs=n_per, steps=1, speed=0.0)[0, :, 0].numpy()
    for b in bars:
        panel.append(b)

    return torch.from_numpy(np.stack(panel[:n_total], axis=0))
