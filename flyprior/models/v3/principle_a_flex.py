"""Principle A v4 (FlexRecurrentA): compact E/L/D with learnable E/I, new Lat/FB, and RNN reg.

Key departures from rigid FlyLatticeA (v3):
1. Compact widths (e.g., base_width=16 or 24) and flexible Lat/FB bottlenecks (no forced 43:12).
2. Learnable Excitation vs Inhibition per channel (no imposed 69%/50% sign masks):
   - "shunting_film": continuous signed gain + shift: h * exp(2*tanh(g/2)) + b
   - "softmax_mix": differentiable 3-way softmax mixture over {EXC, SUB, DIV}
   - "additive": linear residual control (h + b)
   - "fly_fixed": fixed fly sign masks control at matched compact budget
3. Redesigned Lat/FB wiring fixing v3 bottlenecks:
   - "post_res": modulation applied AFTER residual shortcut (no shortcut bypass), cached L1_ff on
     static images (removes 17-28% redundant FLOPs), wider DWConv 5x5 lateral + DWConv 3x3
     feedback + global top-down context for top layer L2 + gated state carry.
   - "mid": L1 conv1 cached on static images; Lat/FB E/I modulation injected BETWEEN conv1 and
     conv2 so spatial 3x3 filters directly process lateral and top-down context.
4. Built-in RNN regularization hooks:
   - Locked (variational) spatial dropout shared across all timesteps t=0..T-1
   - Zoneout on recurrent state updates during training
   - Temporal Activation Regularization (TAR) loss: mean ||h_t - h_{t-1}||^2
   - GroupNorm default inside L for clean test-time extrapolation (T=2 -> T=4, 6)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.gates import ADD, DIV, SUB, fixed_kinds
from flyprior.models.heads import ClassifierHead
from flyprior.models.principle_a import StepBatchNorm


def _make_norm(norm_type: str, ch: int, max_steps: int) -> nn.Module:
    if norm_type == "group":
        # Pick largest divisor of ch <= 8 (or 1)
        for g in (8, 4, 2, 1):
            if ch % g == 0:
                return nn.GroupNorm(g, ch)
        return nn.GroupNorm(1, ch)
    if norm_type == "step_bn":
        return StepBatchNorm(nn.BatchNorm2d(ch), max_steps)
    if norm_type == "bn":
        return nn.BatchNorm2d(ch)
    raise ValueError(f"Unknown norm_type: {norm_type!r}")


def _set_step(module: nn.Module, t: int) -> None:
    for m in module.modules():
        if isinstance(m, StepBatchNorm):
            m.t = min(t, m.running_mean.shape[0] - 1)


def _apply_locked_mask(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    return x if mask is None else x * mask


class SpatialLateral(nn.Module):
    """Wider-RF lateral pathway reading h_{t-1}^l directly (active immediately at t=1 for T=2)."""

    def __init__(self, width: int, d_lat: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        self.dw = nn.Conv2d(
            width,
            width,
            kernel_size,
            stride=1,
            padding=pad,
            dilation=dilation,
            groups=width,
            bias=False,
        )
        self.pw = nn.Conv2d(width, d_lat, 1, bias=False)
        self.norm = _make_norm("group", d_lat, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.pw(self.dw(h))))


class SpatialFeedback(nn.Module):
    """Top-down feedback with spatial 3x3 depthwise filtering (and optional global context)."""

    def __init__(self, above_ch: int, d_fb: int, global_only: bool = False):
        super().__init__()
        self.global_only = global_only
        self.pw = nn.Conv2d(above_ch, d_fb, 1, bias=False)
        if not global_only:
            self.dw = nn.Conv2d(d_fb, d_fb, 3, stride=1, padding=1, groups=d_fb, bias=False)
        else:
            self.dw = None
        self.norm = _make_norm("group", d_fb, 1)

    def forward(self, above: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        if self.global_only:
            ctx = above.mean(dim=(-2, -1), keepdim=True)
            f = F.silu(self.norm(self.pw(ctx)))
            return f.expand(-1, -1, target_hw[0], target_hw[1])
        f = self.pw(above)
        assert self.dw is not None
        f = F.silu(self.norm(self.dw(f)))
        if f.shape[-2:] != target_hw:
            f = F.interpolate(f, size=target_hw, mode="bilinear", align_corners=False)
        return f


class LearnableEIModulator(nn.Module):
    """Parallel Lateral + Feedback modulator with learnable or controlled E/I behavior.

    Modes:
    - "shunting_film": y = h * exp(2 * tanh((g_lat + g_fb)/2)) + (b_lat + b_fb)
      Fully unconstrained sign per channel and pathway; g < 0 is divisive/shunting inhibition,
      g > 0 is multiplicative excitation; b < 0 subtractive inhibition, b > 0 additive excitation.
    - "softmax_mix": per-channel learnable softmax over {ADD (exc), SUB (inh), DIV (inh)},
      initialized neutrally (50% EXC, 25% SUB, 25% DIV) separately for Lat and FB.
    - "additive": linear residual control y = h + b_lat + b_fb.
    - "fly_fixed": fixed fly sign masks (69% inh FB, 50% inh Lat) for controlled comparison.
    """

    def __init__(
        self,
        out_ch: int,
        d_lat: int,
        d_fb: int,
        mode: str = "shunting_film",
        *,
        b0: float = 3.0,
        gen: torch.Generator | None = None,
        fb_inhibitory: float = 0.69,
        lat_inhibitory: float = 0.50,
    ):
        super().__init__()
        assert mode in ("shunting_film", "softmax_mix", "additive", "fly_fixed")
        self.out_ch = out_ch
        self.d_lat = d_lat
        self.d_fb = d_fb
        self.mode = mode
        self.b0 = b0
        self.has_fb = d_fb > 0

        if mode == "shunting_film":
            self.lat_mul = nn.Conv2d(d_lat, out_ch, 1, bias=False)
            self.lat_add = nn.Conv2d(d_lat, out_ch, 1, bias=False)
            nn.init.zeros_(self.lat_mul.weight)
            nn.init.zeros_(self.lat_add.weight)
            if self.has_fb:
                self.fb_mul = nn.Conv2d(d_fb, out_ch, 1, bias=False)
                self.fb_add = nn.Conv2d(d_fb, out_ch, 1, bias=False)
                nn.init.zeros_(self.fb_mul.weight)
                nn.init.zeros_(self.fb_add.weight)
        elif mode == "additive":
            self.lat_add = nn.Conv2d(d_lat, out_ch, 1, bias=False)
            nn.init.zeros_(self.lat_add.weight)
            if self.has_fb:
                self.fb_add = nn.Conv2d(d_fb, out_ch, 1, bias=False)
                nn.init.zeros_(self.fb_add.weight)
        elif mode == "softmax_mix":
            self.lat_proj = nn.Conv2d(d_lat, out_ch, 1, bias=False)
            nn.init.zeros_(self.lat_proj.weight)
            self.lat_beta = nn.Parameter(torch.zeros(1, out_ch, 1, 1))
            # Neutral init: softmax([log(2), 0, 0]) = [0.50 EXC, 0.25 SUB, 0.25 DIV]
            init_logits = torch.tensor([math.log(2.0), 0.0, 0.0]).view(1, 1, 3).repeat(1, out_ch, 1)
            self.lat_gate_logits = nn.Parameter(init_logits.clone())
            if self.has_fb:
                self.fb_proj = nn.Conv2d(d_fb, out_ch, 1, bias=False)
                nn.init.zeros_(self.fb_proj.weight)
                self.fb_beta = nn.Parameter(torch.zeros(1, out_ch, 1, 1))
                self.fb_gate_logits = nn.Parameter(init_logits.clone())
        elif mode == "fly_fixed":
            assert gen is not None
            self.lat_proj = nn.Conv2d(d_lat, out_ch, 1, bias=False)
            nn.init.zeros_(self.lat_proj.weight)
            self.lat_beta = nn.Parameter(torch.zeros(1, out_ch, 1, 1))
            lat_kinds = fixed_kinds(out_ch, lat_inhibitory, True, gen)
            self.register_buffer(
                "lat_is_add", torch.tensor([k == ADD for k in lat_kinds]).view(1, -1, 1, 1)
            )
            self.register_buffer(
                "lat_is_sub", torch.tensor([k == SUB for k in lat_kinds]).view(1, -1, 1, 1)
            )
            self.register_buffer(
                "lat_is_div", torch.tensor([k == DIV for k in lat_kinds]).view(1, -1, 1, 1)
            )
            if self.has_fb:
                self.fb_proj = nn.Conv2d(d_fb, out_ch, 1, bias=False)
                nn.init.zeros_(self.fb_proj.weight)
                self.fb_beta = nn.Parameter(torch.zeros(1, out_ch, 1, 1))
                fb_kinds = fixed_kinds(out_ch, fb_inhibitory, True, gen)
                self.register_buffer(
                    "fb_is_add", torch.tensor([k == ADD for k in fb_kinds]).view(1, -1, 1, 1)
                )
                self.register_buffer(
                    "fb_is_sub", torch.tensor([k == SUB for k in fb_kinds]).view(1, -1, 1, 1)
                )
                self.register_buffer(
                    "fb_is_div", torch.tensor([k == DIV for k in fb_kinds]).view(1, -1, 1, 1)
                )

        # Cached runtime stats (updated only when record_stats=True during eval/probe)
        self.last_stats: dict[str, float] = {}
        # (lat_delta, fb_delta) of the last forward with record_deltas=True
        self.last_deltas: tuple[torch.Tensor, torch.Tensor] | None = None

    def _apply_mix(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        beta: torch.Tensor,
        logits: torch.Tensor,
        ablate: str | None = None,
    ) -> torch.Tensor:
        """Ablated branches ("exc": ADD, "inh": SUB and DIV) are replaced by the identity h."""
        probs = F.softmax(logits, dim=-1)  # (1, C, 3)
        p_add = probs[:, :, 0].view(1, -1, 1, 1)
        p_sub = probs[:, :, 1].view(1, -1, 1, 1)
        p_div = probs[:, :, 2].view(1, -1, 1, 1)
        if ablate == "exc":
            y_add = h
        else:
            y_add = h * (1.0 + 0.35 * torch.tanh(z)) + beta.to(z.dtype) * z
        if ablate == "inh":
            y_sub = y_div = h
        else:
            y_sub = h - F.softplus(2.0 * z - self.b0)
            y_div = h / (1.0 + F.softplus(2.0 * z - self.b0))
        return p_add * y_add + p_sub * y_sub + p_div * y_div

    def _apply_fixed(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        beta: torch.Tensor,
        is_add: torch.Tensor,
        is_sub: torch.Tensor,
        is_div: torch.Tensor,
        ablate: str | None = None,
    ) -> torch.Tensor:
        """Ablated channels ("exc": ADD, "inh": SUB and DIV) pass h through unchanged."""
        y = h
        if ablate != "exc":
            y = torch.where(is_add, h * (1.0 + 0.35 * torch.tanh(z)) + beta.to(z.dtype) * z, h)
        if ablate != "inh":
            y = torch.where(is_sub, h - F.softplus(2.0 * z - self.b0), y)
            y = torch.where(is_div, h / (1.0 + F.softplus(2.0 * z - self.b0)), y)
        return y

    def forward(
        self,
        h: torch.Tensor,
        lat_feat: torch.Tensor,
        fb_feat: torch.Tensor | None = None,
        *,
        record_stats: bool = False,
        ablate_fb: str | None = None,
        record_deltas: bool = False,
    ) -> torch.Tensor:
        """Return modulated h. `ablate_fb` in {None, "inh", "exc", "all"} removes the
        inhibitory, excitatory or entire feedback contribution. With `record_deltas`, the
        lateral and feedback contributions are stored in `last_deltas` for R(t) tracing."""
        y, y_lat = self._modulate(h, lat_feat, fb_feat, record_stats, ablate_fb, record_deltas)
        if record_deltas:
            assert y_lat is not None
            with torch.no_grad():
                self.last_deltas = ((y_lat - h).detach(), (y - y_lat).detach())
        return y

    def _modulate(
        self,
        h: torch.Tensor,
        lat_feat: torch.Tensor,
        fb_feat: torch.Tensor | None,
        record_stats: bool,
        ablate_fb: str | None,
        need_lat: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (y, y_lat), where y_lat is h modulated by the lateral pathway alone
        (shunting_film computes it only when `need_lat`)."""
        assert ablate_fb in (None, "inh", "exc", "all")
        if ablate_fb == "all":
            fb_feat = None
        if self.mode == "shunting_film":
            g_lat = self.lat_mul(lat_feat)
            b_lat = self.lat_add(lat_feat)
            y_lat = h * torch.exp(2.0 * torch.tanh(0.5 * g_lat)) + b_lat if need_lat else None
            if self.has_fb and fb_feat is not None:
                g_fb = self.fb_mul(fb_feat)
                b_fb = self.fb_add(fb_feat)
                if ablate_fb == "inh":
                    g_fb, b_fb = g_fb.clamp_min(0), b_fb.clamp_min(0)
                elif ablate_fb == "exc":
                    g_fb, b_fb = g_fb.clamp_max(0), b_fb.clamp_max(0)
                g_tot = g_lat + g_fb
                b_tot = b_lat + b_fb
            else:
                g_fb = b_fb = None
                g_tot = g_lat
                b_tot = b_lat
            gain = torch.exp(2.0 * torch.tanh(0.5 * g_tot))
            y = h * gain + b_tot
            if record_stats:
                with torch.no_grad():
                    d_lat = h * (torch.exp(2.0 * torch.tanh(0.5 * g_lat)) - 1.0) + b_lat
                    self.last_stats = {
                        "lat_inh_delta_frac": float((d_lat < 0).float().mean().item()),
                        "lat_inh_gain_frac": float((g_lat < 0).float().mean().item()),
                        "lat_mul_rms": float(g_lat.float().pow(2).mean().sqrt().item()),
                        "lat_add_rms": float(b_lat.float().pow(2).mean().sqrt().item()),
                    }
                    if g_fb is not None and b_fb is not None:
                        d_fb = h * (torch.exp(2.0 * torch.tanh(0.5 * g_fb)) - 1.0) + b_fb
                        self.last_stats.update(
                            {
                                "fb_inh_delta_frac": float((d_fb < 0).float().mean().item()),
                                "fb_inh_gain_frac": float((g_fb < 0).float().mean().item()),
                                "fb_mul_rms": float(g_fb.float().pow(2).mean().sqrt().item()),
                                "fb_add_rms": float(b_fb.float().pow(2).mean().sqrt().item()),
                            }
                        )
            return y, y_lat

        if self.mode == "additive":
            b_lat = self.lat_add(lat_feat)
            b_fb = self.fb_add(fb_feat) if (self.has_fb and fb_feat is not None) else None
            if b_fb is not None and ablate_fb == "inh":
                b_fb = b_fb.clamp_min(0)
            elif b_fb is not None and ablate_fb == "exc":
                b_fb = b_fb.clamp_max(0)
            y_lat = h + b_lat
            y = y_lat + (b_fb if b_fb is not None else 0.0)
            if record_stats:
                with torch.no_grad():
                    self.last_stats = {
                        "lat_inh_delta_frac": float((b_lat < 0).float().mean().item()),
                        "lat_add_rms": float(b_lat.float().pow(2).mean().sqrt().item()),
                    }
                    if b_fb is not None:
                        self.last_stats["fb_inh_delta_frac"] = float(
                            (b_fb < 0).float().mean().item()
                        )
                        self.last_stats["fb_add_rms"] = float(
                            b_fb.float().pow(2).mean().sqrt().item()
                        )
            return y, y_lat

        if self.mode == "softmax_mix":
            z_lat = self.lat_proj(lat_feat)
            y_lat = self._apply_mix(h, z_lat, self.lat_beta, self.lat_gate_logits)
            if self.has_fb and fb_feat is not None:
                z_fb = self.fb_proj(fb_feat)
                y = self._apply_mix(
                    y_lat, z_fb, self.fb_beta, self.fb_gate_logits, ablate=ablate_fb
                )
            else:
                y = y_lat
            if record_stats:
                with torch.no_grad():
                    p_lat = F.softmax(self.lat_gate_logits, dim=-1)[0]
                    self.last_stats = {
                        "lat_p_exc": float(p_lat[:, 0].mean().item()),
                        "lat_p_sub": float(p_lat[:, 1].mean().item()),
                        "lat_p_div": float(p_lat[:, 2].mean().item()),
                        "lat_inh_delta_frac": float(((y_lat - h) < 0).float().mean().item()),
                    }
                    if self.has_fb and fb_feat is not None:
                        p_fb = F.softmax(self.fb_gate_logits, dim=-1)[0]
                        self.last_stats.update(
                            {
                                "fb_p_exc": float(p_fb[:, 0].mean().item()),
                                "fb_p_sub": float(p_fb[:, 1].mean().item()),
                                "fb_p_div": float(p_fb[:, 2].mean().item()),
                                "fb_inh_delta_frac": float(((y - y_lat) < 0).float().mean().item()),
                            }
                        )
            return y, y_lat

        # fly_fixed
        z_lat = self.lat_proj(lat_feat)
        y_lat = self._apply_fixed(
            h, z_lat, self.lat_beta, self.lat_is_add, self.lat_is_sub, self.lat_is_div
        )
        if self.has_fb and fb_feat is not None:
            z_fb = self.fb_proj(fb_feat)
            y = self._apply_fixed(
                y_lat,
                z_fb,
                self.fb_beta,
                self.fb_is_add,
                self.fb_is_sub,
                self.fb_is_div,
                ablate=ablate_fb,
            )
        else:
            y = y_lat
        if record_stats:
            with torch.no_grad():
                self.last_stats = {
                    "lat_inh_delta_frac": float(((y_lat - h) < 0).float().mean().item()),
                }
                if self.has_fb and fb_feat is not None:
                    self.last_stats["fb_inh_delta_frac"] = float(
                        ((y - y_lat) < 0).float().mean().item()
                    )
        return y, y_lat


class FlexCoreBlock(nn.Module):
    """Residual block inside core L supporting both 'post_res' and 'mid' modulation injection."""

    def __init__(self, in_ch: int, out_ch: int, stride: int, norm_type: str, max_steps: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.norm1 = _make_norm(norm_type, out_ch, max_steps)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.norm2 = _make_norm(norm_type, out_ch, max_steps)
        if in_ch == out_ch and stride == 1:
            self.shortcut: nn.Module = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                _make_norm(norm_type, out_ch, max_steps),
            )

    def forward_part1(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.norm1(self.conv1(x)), self.shortcut(x)

    def forward_part2(self, h1_mod: torch.Tensor, shortcut: torch.Tensor) -> torch.Tensor:
        return self.norm2(self.conv2(F.relu(h1_mod))) + shortcut

    def forward_full(self, x: torch.Tensor) -> torch.Tensor:
        h1, sc = self.forward_part1(x)
        return self.forward_part2(h1, sc)


class GatedCarry(nn.Module):
    """Lightweight ConvGRU-style update gate: h_t = (1 - z) * h_{t-1} + z * cand."""

    def __init__(self, ch: int, init_bias: float = 1.0):
        super().__init__()
        self.gate = nn.Conv2d(2 * ch, ch, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, init_bias)  # sigmoid(1.0) ~= 0.73

    def forward(self, h_prev: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        z = torch.sigmoid(self.gate(torch.cat([h_prev, cand], dim=1)))
        return (1.0 - z) * h_prev + z * cand


class GlobalReadoutCarry(nn.Module):
    """Shift-invariant pooled readout accumulator: g_t = (1 - z) * g_{t-1} + z * g_cand."""

    def __init__(self, ch: int, init_bias: float = 0.0):
        super().__init__()
        self.gate = nn.Linear(2 * ch, ch, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, init_bias)  # sigmoid(0.0) = 0.50

    def forward(self, g_prev: torch.Tensor, g_cand: torch.Tensor) -> torch.Tensor:
        z = torch.sigmoid(self.gate(torch.cat([g_prev, g_cand], dim=1)))
        return (1.0 - z) * g_prev + z * g_cand


class FlexRecurrentA(nn.Module):
    """Flexible compact Principle A architecture and all matched controls."""

    def __init__(
        self,
        *,
        in_ch: int = 3,
        num_classes: int = 100,
        gen: torch.Generator | None = None,
        base_width: int = 24,
        widths: list[int] | None = None,
        timesteps: int = 2,
        unshared_depth: int = 1,  # >1 for A-ff-flops-deep (unshared unrolled FF)
        recurrent: bool = True,
        stateless: bool = False,
        # "shunting_film" | "softmax_mix" | "additive" | "fly_fixed" | "none"
        ei_mode: str = "shunting_film",
        wiring: str = "post_res",  # "post_res" | "mid"
        alpha_lat: float = 0.5,
        alpha_fb: float = 0.375,
        lat_kernel: int = 5,
        lat_dilation: int = 1,
        top_global_fb: bool = True,
        gated_carry: bool = True,
        global_readout_carry: bool = False,
        norm_type: str = "group",
        locked_drop_p: float = 0.0,
        rec_drop_p: float = 0.0,
        zoneout_p: float = 0.0,
    ):
        super().__init__()
        if widths is None:
            widths = [base_width, 2 * base_width, 4 * base_width, 4 * base_width]
        assert len(widths) == 4, "Expected [w_e, w_l1, w_l2, w_d]"
        self.widths = list(widths)
        self.core_layers = 2
        self.timesteps = timesteps if recurrent else 1
        self.recurrent = recurrent
        self.stateless = stateless
        self.ei_mode = ei_mode
        self.wiring = wiring
        self.gated_carry = gated_carry and recurrent and (not stateless)
        self.global_readout_carry = global_readout_carry and recurrent and (not stateless)
        self.locked_drop_p = locked_drop_p
        self.rec_drop_p = rec_drop_p
        self.zoneout_p = zoneout_p
        self.unshared_depth = unshared_depth

        w_e, w_l1, w_l2, w_d = self.widths
        w_l = [w_l1, w_l2]

        # E: Early forward-only stem + 1 block
        self.E = nn.Sequential(
            conv_bn(in_ch, w_e),
            ConvBlock(w_e, w_e, 1, 2),
        )

        # L: Core layers (optionally unshared_depth > 1 for A-ff-flops-deep control)
        if not recurrent and unshared_depth > 1:
            # Unshared unrolled FF: first pass downsamples, subsequent passes stride=1
            self.L_ff = nn.ModuleList(
                [
                    FlexCoreBlock(w_e, w_l1, stride=2, norm_type=norm_type, max_steps=1),
                    FlexCoreBlock(w_l1, w_l2, stride=2, norm_type=norm_type, max_steps=1),
                ]
            )
            self.L_extra = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            FlexCoreBlock(w_l1, w_l1, stride=1, norm_type=norm_type, max_steps=1),
                            FlexCoreBlock(w_l2, w_l2, stride=1, norm_type=norm_type, max_steps=1),
                        ]
                    )
                    for _ in range(unshared_depth - 1)
                ]
            )
        else:
            self.L_ff = nn.ModuleList(
                [
                    FlexCoreBlock(
                        w_e, w_l1, stride=2, norm_type=norm_type, max_steps=max(timesteps, 4)
                    ),
                    FlexCoreBlock(
                        w_l1, w_l2, stride=2, norm_type=norm_type, max_steps=max(timesteps, 4)
                    ),
                ]
            )
            self.L_extra = None

        # D: Late forward-only readout
        self.D = ConvBlock(w_l2, w_d, stride=2, depth=2)
        self.head = ClassifierHead(w_d, num_classes)

        self.d_lat = [max(4, round(alpha_lat * c)) for c in w_l]
        self.d_fb = [
            max(4, round(alpha_fb * w_l1)),
            max(4, round(alpha_fb * w_l2)) if top_global_fb else 0,
        ]

        self.lat_cells = nn.ModuleList()
        self.fb_cells = nn.ModuleList()
        self.modulators = nn.ModuleList()
        self.carries = nn.ModuleList()

        if recurrent and ei_mode != "none":
            for li in range(self.core_layers):
                self.lat_cells.append(
                    SpatialLateral(
                        w_l[li], self.d_lat[li], kernel_size=lat_kernel, dilation=lat_dilation
                    )
                )
                if li == 0:
                    above_ch = w_l[0] if stateless else w_l[1]
                    self.fb_cells.append(SpatialFeedback(above_ch, self.d_fb[0], global_only=False))
                elif top_global_fb:
                    self.fb_cells.append(SpatialFeedback(w_l[1], self.d_fb[1], global_only=True))
                else:
                    self.fb_cells.append(nn.Identity())

                self.modulators.append(
                    LearnableEIModulator(
                        w_l[li],
                        self.d_lat[li],
                        self.d_fb[li],
                        mode=ei_mode,
                        gen=gen,
                    )
                )
                if self.gated_carry:
                    self.carries.append(GatedCarry(w_l[li]))

        self.readout_carry: GlobalReadoutCarry | None = (
            GlobalReadoutCarry(w_d) if self.global_readout_carry else None
        )

        self.record_ei_stats: bool = False
        self.last_tar_loss: torch.Tensor | None = None
        # Probe hooks matching FlyLatticeA: causal feedback ablation and trace capture
        self.ablate_fb: str | None = None  # None | "inh" | "exc" | "all"
        self.trace: dict | None = None

    def _sample_locked_masks(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> list[torch.Tensor | None]:
        if not self.training or self.locked_drop_p <= 0.0:
            return [None, None]
        keep = 1.0 - self.locked_drop_p
        masks = []
        for ch in self.widths[1:3]:
            m = (torch.rand(batch_size, ch, 1, 1, device=device) < keep).to(dtype) / keep
            masks.append(m)
        return masks

    def _sample_rec_masks(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
        """Variational (locked across timesteps) channel dropout on lat_feat/fb_feat only."""
        if not self.training or self.rec_drop_p <= 0.0 or not self.recurrent:
            return [None, None], [None, None]
        keep = 1.0 - self.rec_drop_p
        lat_masks: list[torch.Tensor | None] = []
        fb_masks: list[torch.Tensor | None] = []
        for li in range(self.core_layers):
            lat_masks.append(
                (torch.rand(batch_size, self.d_lat[li], 1, 1, device=device) < keep).to(dtype)
                / keep
            )
            if self.d_fb[li] > 0:
                fb_masks.append(
                    (torch.rand(batch_size, self.d_fb[li], 1, 1, device=device) < keep).to(dtype)
                    / keep
                )
            else:
                fb_masks.append(None)
        return lat_masks, fb_masks

    def _record(
        self,
        t: int,
        li: int,
        h_l: torch.Tensor,
        ff: torch.Tensor,
        deltas: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Store the state and per-sample RMS of FF drive, Lat and FB deltas in `self.trace`.

        `h_live` keeps the graph-attached state for gradient probes (signed ERF)."""
        assert self.trace is not None

        def _rms(v: torch.Tensor):
            return v.detach().float().pow(2).mean(dim=(1, 2, 3)).sqrt().cpu().numpy()

        zero = np.zeros(h_l.shape[0], dtype=np.float32)
        self.trace.setdefault("h_states", {})[(t, li)] = h_l.detach().cpu()
        self.trace.setdefault("h_live", {})[(t, li)] = h_l
        self.trace.setdefault("ff_norm", []).append((t, li, _rms(ff)))
        self.trace.setdefault("lat_delta", []).append(
            (t, li, _rms(deltas[0]) if deltas is not None else zero)
        )
        self.trace.setdefault("fb_delta", []).append(
            (t, li, _rms(deltas[1]) if deltas is not None else zero)
        )

    def forward_all_steps(
        self,
        x: torch.Tensor,
        steps: int | None = None,
    ) -> torch.Tensor:
        seq_input = x.dim() == 5
        T = x.shape[1] if seq_input else (steps or self.timesteps)
        if not self.recurrent:
            T = 1

        b = x.shape[0]
        masks = self._sample_locked_masks(b, x.device, x.dtype)
        lat_masks, fb_masks = self._sample_rec_masks(b, x.device, x.dtype)

        if not self.recurrent:
            e = self.E(x[:, 0] if seq_input else x)
            h0 = _apply_locked_mask(F.relu(self.L_ff[0].forward_full(e)), masks[0])
            if self.L_extra is not None:
                for pair in self.L_extra:
                    h0 = _apply_locked_mask(F.relu(pair[0].forward_full(h0)), masks[0])
            h1 = _apply_locked_mask(F.relu(self.L_ff[1].forward_full(h0)), masks[1])
            if self.L_extra is not None:
                for pair in self.L_extra:
                    h1 = _apply_locked_mask(F.relu(pair[1].forward_full(h1)), masks[1])
            if self.trace is not None:
                self._record(0, 0, h0, h0, None)
                self._record(0, 1, h1, h1, None)
            self.last_tar_loss = None
            return self.head(self.D(h1)).unsqueeze(0)

        e_static = None if seq_input else self.E(x)
        # Cache static L1 feedforward computation to eliminate 17-28% wasted FLOPs in A1!
        cached_l1_full = None
        cached_l1_p1 = None
        if not seq_input and self.L_ff[0].norm1.__class__ is not StepBatchNorm:
            if self.wiring == "post_res":
                cached_l1_full = self.L_ff[0].forward_full(e_static)
            else:
                cached_l1_p1 = self.L_ff[0].forward_part1(e_static)

        h_prev: list[torch.Tensor] | None = None
        g_prev: torch.Tensor | None = None
        step_logits: list[torch.Tensor] = []
        tar_terms: list[torch.Tensor] = []

        for t in range(T):
            _set_step(self.L_ff, t)
            e_t = self.E(x[:, t]) if seq_input else e_static
            h_cur: list[torch.Tensor] = []

            for li in range(self.core_layers):
                inp = e_t if li == 0 else h_cur[li - 1]
                has_mod = (self.ei_mode != "none") and (t > 0)
                tracing = self.trace is not None

                if self.wiring == "post_res":
                    if li == 0 and cached_l1_full is not None:
                        drive = cached_l1_full
                    else:
                        drive = self.L_ff[li].forward_full(inp)
                    if has_mod:
                        if self.stateless:
                            lat_src = F.relu(drive)
                            fb_src = F.relu(drive) if self.d_fb[li] > 0 else None
                        else:
                            assert h_prev is not None
                            lat_src = h_prev[li]
                            if li == 0:
                                fb_src = h_prev[1]
                            elif self.d_fb[li] > 0:
                                fb_src = h_prev[1]
                            else:
                                fb_src = None
                        lat_feat = _apply_locked_mask(self.lat_cells[li](lat_src), lat_masks[li])
                        fb_feat = (
                            _apply_locked_mask(
                                self.fb_cells[li](fb_src, drive.shape[-2:]), fb_masks[li]
                            )
                            if fb_src is not None
                            else None
                        )
                        y = self.modulators[li](
                            drive,
                            lat_feat,
                            fb_feat,
                            record_stats=self.record_ei_stats,
                            ablate_fb=self.ablate_fb,
                            record_deltas=tracing,
                        )
                    else:
                        y = drive
                    ff = drive
                    cand = F.relu(y)
                else:
                    # "mid" wiring: inject E/I modulation between conv1 and conv2
                    # so conv2 directly processes lateral + top-down context
                    if li == 0 and cached_l1_p1 is not None:
                        h1, sc = cached_l1_p1
                    else:
                        h1, sc = self.L_ff[li].forward_part1(inp)
                    if has_mod:
                        if self.stateless:
                            lat_src = F.relu(h1)
                            fb_src = F.relu(h1) if self.d_fb[li] > 0 else None
                        else:
                            assert h_prev is not None
                            lat_src = h_prev[li]
                            fb_src = h_prev[1] if (li == 0 or self.d_fb[li] > 0) else None
                        lat_feat = _apply_locked_mask(self.lat_cells[li](lat_src), lat_masks[li])
                        fb_feat = (
                            _apply_locked_mask(
                                self.fb_cells[li](fb_src, h1.shape[-2:]), fb_masks[li]
                            )
                            if fb_src is not None
                            else None
                        )
                        h1_mod = self.modulators[li](
                            h1,
                            lat_feat,
                            fb_feat,
                            record_stats=self.record_ei_stats,
                            ablate_fb=self.ablate_fb,
                            record_deltas=tracing,
                        )
                    else:
                        h1_mod = h1
                    ff = h1
                    cand = F.relu(self.L_ff[li].forward_part2(h1_mod, sc))

                cand = _apply_locked_mask(cand, masks[li])

                if t > 0 and h_prev is not None:
                    if self.gated_carry:
                        h_l = self.carries[li](h_prev[li], cand)
                    else:
                        h_l = cand
                    # Zoneout: stochastically preserve previous state during training
                    if self.training and self.zoneout_p > 0.0:
                        z_mask = (
                            torch.rand(b, h_l.shape[1], 1, 1, device=h_l.device) < self.zoneout_p
                        )
                        h_l = torch.where(z_mask, h_prev[li], h_l)
                    tar_terms.append((h_l - h_prev[li]).float().pow(2).mean())
                else:
                    h_l = cand

                h_cur.append(h_l)
                if tracing:
                    deltas = self.modulators[li].last_deltas if has_mod else None
                    self._record(t, li, h_l, ff, deltas)

            h_prev = h_cur
            if self.readout_carry is not None:
                g_cand = self.D(h_prev[-1]).mean(dim=(2, 3))
                g_prev = g_cand if g_prev is None else self.readout_carry(g_prev, g_cand)
                step_logits.append(self.head.fc(g_prev))
            else:
                step_logits.append(self.head(self.D(h_prev[-1])))

        self.last_tar_loss = sum(tar_terms) / len(tar_terms) if tar_terms else None
        return torch.stack(step_logits, dim=0)

    def forward(self, x: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        out = self.forward_all_steps(x, steps=steps)
        if self.training:
            return out
        return out[-1]

    def ei_telemetry(self) -> dict[str, float]:
        """Collect learned E/I stats across core layers after eval with record_ei_stats=True."""
        out: dict[str, float] = {}
        for li, mod in enumerate(self.modulators):
            for k, v in mod.last_stats.items():
                out[f"L{li + 1}/{k}"] = v
        return out

    def mech_telemetry(self) -> dict[str, float]:
        """E/I telemetry under the tracker's `mech/` prefix (needs a record_ei_stats forward)."""
        return {f"mech/ei/{k}": v for k, v in self.ei_telemetry().items()}
