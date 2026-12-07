"""Principle A v3: FlyLatticeA (E / L / D split + companion lateral state + J3 feedback).

Implements SPEC_v3.md Section 2.1 and all Principle A controls (Section 4.1):
- A-fly: E / L / D, Lat:FB = 43:12, 69% inh FB (34.5% DIV, 34.5% SUB) + 50% inh Lat,
  post-norm zero-init.
- A-ff-flops: E + L(T=1) + D pure feedforward widened to match 4-step A-fly FLOPs (+-2%).
- A-ff-params: E + L(T=1) + D pure feedforward matched in parameter count (+-2%).
- A-stateless-mod: identical E / L / D and sign gates, but modulation reads current-step drive
  only (no r_{t-1}, no h_{t-1}, no top-down feedback from above).
- A-null-sign: identical FlyLatticeA with inverted/random sign structure (e.g., 69% exc FB) or
  inverted Lat:FB ratio (12:43).
- A-free: identical streams with unconstrained gradient-learned modulation weights.

Supports both A1 (static images, anytime random T_batch in training) and A2 (sequential T frames
where E runs per frame x_t). Also exposes causal ablation hooks (`ablate_fb` in {"inh", "exc",
"all", None}, `ablate_lat`) and mechanistic trace capture for XAI probes (`flyprior/probes/`).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.gates import ADD, DIV, SUB, fixed_kinds
from flyprior.models.heads import ClassifierHead
from flyprior.models.principle_a import StepBatchNorm


def _make_norm(norm_type: str, ch: int, max_steps: int) -> nn.Module:
    if norm_type == "step_bn":
        return StepBatchNorm(nn.BatchNorm2d(ch), max_steps)
    if norm_type == "group":
        groups = math.gcd(ch, 8) or 1
        return nn.GroupNorm(groups, ch)
    raise ValueError(f"Unknown norm_type: {norm_type}")


def _set_step(module: nn.Module, t: int) -> None:
    for m in module.modules():
        if isinstance(m, StepBatchNorm):
            m.t = min(t, m.running_mean.shape[0] - 1)


class FlyModulator(nn.Module):
    """Post-norm, zero-initialized modulation with fixed fly sign masks or unconstrained ('free').

    At optimization step 0, P_out is zero so z = 0:
    - ADD: h * (1 + 0.35 * tanh(0)) + beta * 0 = h
    - SUB: h - softplus(-b0) (b0 = 3.0 -> softplus(-3) = 0.0486, near-identity)
    - DIV: h / (1 + softplus(-b0))
    - FREE: h + 0 = h
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kinds: list[int] | None,
        *,
        b0: float = 3.0,
        free: bool = False,
    ):
        super().__init__()
        self.free = free
        self.b0 = b0
        self.proj = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        nn.init.zeros_(self.proj.weight)

        if free:
            self.beta = nn.Parameter(torch.ones(1, out_ch, 1, 1))
            self.register_buffer("kinds", torch.full((out_ch,), -1, dtype=torch.long))
            self._counts = {"add": 0, "sub": 0, "div": 0, "free": out_ch}
        else:
            assert kinds is not None and len(kinds) == out_ch
            self._counts = {
                "add": kinds.count(ADD),
                "sub": kinds.count(SUB),
                "div": kinds.count(DIV),
            }
            self.register_buffer("kinds", torch.tensor(kinds, dtype=torch.long))
            for attr, val in (("is_add", ADD), ("is_sub", SUB), ("is_div", DIV)):
                mask = torch.tensor([k == val for k in kinds]).view(1, -1, 1, 1)
                self.register_buffer(attr, mask)
            n_add = self._counts["add"]
            self.beta = nn.Parameter(torch.zeros(1, n_add, 1, 1)) if n_add > 0 else None
            if n_add > 0:
                self.register_buffer(
                    "add_idx", torch.tensor([i for i, k in enumerate(kinds) if k == ADD])
                )

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def forward(
        self,
        h_tilde: torch.Tensor,
        signal: torch.Tensor,
        *,
        ablate: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (modulated_h, delta) where delta is modulated_h - h_tilde for R(t) tracing."""
        z = self.proj(signal)
        if self.free:
            if ablate == "all":
                return h_tilde, torch.zeros_like(h_tilde)
            delta = self.beta.to(z.dtype) * z
            if ablate in ("inh", "exc"):
                eff_sign = self.beta * self.proj.weight.sum(dim=(1, 2, 3)).view(1, -1, 1, 1)
                sign_mask = (eff_sign < 0) if ablate == "inh" else (eff_sign >= 0)
                delta = torch.where(sign_mask.to(z.device), torch.zeros_like(delta), delta)
            return h_tilde + delta, delta

        if ablate == "all":
            return h_tilde, torch.zeros_like(h_tilde)

        y = h_tilde
        # Excitatory ADD channels
        if self._counts["add"] > 0 and ablate != "exc":
            beta_full = torch.zeros(1, h_tilde.shape[1], 1, 1, device=h_tilde.device, dtype=z.dtype)
            if self.beta is not None:
                beta_full[:, self.add_idx, :, :] = self.beta.to(z.dtype)
            add_y = h_tilde * (1.0 + 0.35 * torch.tanh(z)) + beta_full * z
            y = torch.where(self.is_add, add_y, y)

        # Inhibitory SUB and DIV channels (2*z - b0 gives crisp gradient at z=0 with b0=3.0)
        if ablate != "inh":
            if self._counts["sub"] > 0:
                sub_y = h_tilde - F.softplus(2.0 * z - self.b0)
                y = torch.where(self.is_sub, sub_y, y)
            if self._counts["div"] > 0:
                div_y = h_tilde / (1.0 + F.softplus(2.0 * z - self.b0))
                y = torch.where(self.is_div, div_y, y)

        return y, y - h_tilde


class CompanionLateral(nn.Module):
    """Lightweight horizontal companion state r^l_t (SPEC_v3.md Section 2.1)."""

    def __init__(self, width: int, d_lat: int, stateless: bool = False):
        super().__init__()
        self.width = width
        self.d_lat = d_lat
        self.stateless = stateless
        self.dw = nn.Conv2d(width, width, 3, 1, 1, groups=width, bias=False)
        self.pw = nn.Conv2d(width, d_lat, 1, bias=False)
        self.norm = _make_norm("group", d_lat, 1)
        self.gate = nn.Conv2d(width + d_lat, d_lat, 1, bias=True)

    def forward(
        self, h_src: torch.Tensor, r_prev: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = F.relu(self.norm(self.pw(self.dw(h_src))))
        g = torch.sigmoid(self.gate(torch.cat([h_src, c], dim=1)))
        if self.stateless or r_prev is None:
            r = (1.0 - g) * c
        else:
            r = g * r_prev + (1.0 - g) * c
        return r, g


class JacobiFeedback(nn.Module):
    """Top-down feedback bottleneck (J3 Jacobi Refiner) from h^{l+1}_{t-1} (and top h^K_{t-1})."""

    def __init__(self, above_ch: int, d_fb: int, top_ch: int | None = None):
        super().__init__()
        in_ch = above_ch + (top_ch or 0)
        self.proj = nn.Conv2d(in_ch, d_fb, 1, bias=False)
        self.norm = _make_norm("group", d_fb, 1)

    def forward(
        self,
        above: torch.Tensor,
        target_hw: tuple[int, int],
        top: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if top is not None:
            if top.shape[-2:] != above.shape[-2:]:
                top = F.interpolate(
                    top, size=above.shape[-2:], mode="bilinear", align_corners=False
                )
            src = torch.cat([above, top], dim=1)
        else:
            src = above
        f = F.relu(self.norm(self.proj(src)))
        return F.interpolate(f, size=target_hw, mode="bilinear", align_corners=False)


class LatticeLayer(nn.Module):
    """Recurrent layer in core L: FF conv + norm + post-norm signed modulation + residual."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int,
        extra_blocks: int,
        max_steps: int,
        norm_type: str,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.norm1 = _make_norm(norm_type, out_ch, max_steps)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.norm2 = _make_norm(norm_type, out_ch, max_steps)
        if in_ch == out_ch and stride == 1:
            self.shortcut: nn.Module = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1, stride, bias=False)
        self.extra = (
            nn.Sequential(*[ConvBlock(out_ch, out_ch, 1, 2) for _ in range(extra_blocks)])
            if extra_blocks > 0
            else nn.Identity()
        )

    def forward_ff(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute normalized vertical pre-activation h_tilde and residual shortcut."""
        h1 = F.relu(self.norm1(self.conv1(x)))
        h_tilde = self.norm2(self.conv2(h1))
        return h_tilde, self.shortcut(x)

    def finish(self, y: torch.Tensor, shortcut: torch.Tensor) -> torch.Tensor:
        return self.extra(F.relu(y + shortcut))


class FlyLatticeA(nn.Module):
    """FlyPrior v3 Principle A architecture and its matched controls."""

    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int = 48,
        widths: list[int] | None = None,
        blocks_e: int = 1,
        blocks_l: int = 1,
        blocks_d: int = 1,
        core_layers: int = 2,
        timesteps: int = 4,
        alpha_lat: float = 0.5,
        lat_fb_ratio: tuple[int, int] = (43, 12),
        fb_inhibitory: float = 0.69,
        lat_inhibitory: float = 0.50,
        gates: str = "fly",
        stateless: bool = False,
        recurrent: bool = True,
        norm_type: str = "step_bn",
        anytime_train: bool = True,
        b0: float = 3.0,
    ):
        super().__init__()
        assert core_layers >= 2, "Core L needs at least 2 layers (L1, L2)"
        assert gates in ("fly", "free", "none")

        if widths is None:
            # E: w, L1..LK: 2w, 4w, ..., D: 4w (balanced core vs readout capacity)
            widths = [base_width * (2 ** min(i, 2)) for i in range(core_layers + 2)]
        assert len(widths) == core_layers + 2
        self.widths = list(widths)
        self.core_layers = core_layers
        self.timesteps = timesteps if recurrent else 1
        self.recurrent = recurrent
        self.stateless = stateless
        self.gates_mode = gates
        self.anytime_train = anytime_train

        w_e = self.widths[0]
        w_l = self.widths[1 : 1 + core_layers]
        w_d = self.widths[-1]

        # E: Early forward-only block (stem + Stage 1 at full resolution)
        self.E = nn.Sequential(
            conv_bn(in_ch, w_e),
            *[ConvBlock(w_e, w_e, 1, 2) for _ in range(blocks_e)],
        )

        # L: Recurrent Lattice Core (K stages, strided downsampling at entry of each L layer)
        l_in = [w_e] + w_l[:-1]
        self.L_ff = nn.ModuleList(
            [
                LatticeLayer(
                    l_in[layer_idx],
                    w_l[layer_idx],
                    stride=2,
                    extra_blocks=max(0, blocks_l - 1),
                    max_steps=max(timesteps, 4),
                    norm_type=norm_type,
                )
                for layer_idx in range(core_layers)
            ]
        )

        # D: Late forward-only readout (Stage 4 at H/8 x W/8 + GAP + ClassifierHead)
        self.D = nn.Sequential(
            ConvBlock(w_l[-1], w_d, stride=2, depth=2),
            *[ConvBlock(w_d, w_d, stride=1, depth=2) for _ in range(max(0, blocks_d - 1))],
        )
        self.head = ClassifierHead(w_d, num_classes)

        self.d_lat = [max(4, round(alpha_lat * c)) for c in w_l]
        lat_num, fb_num = lat_fb_ratio
        self.d_fb = [max(2, round((fb_num / lat_num) * dl)) for dl in self.d_lat[:-1]]

        self.lat_cells = nn.ModuleList()
        self.lat_mods = nn.ModuleList()
        self.fb_cells = nn.ModuleList()
        self.fb_mods = nn.ModuleList()

        if recurrent and gates != "none":
            free_mode = gates == "free"
            for li in range(core_layers):
                self.lat_cells.append(
                    CompanionLateral(w_l[li], self.d_lat[li], stateless=stateless)
                )
                lat_kinds = None if free_mode else fixed_kinds(w_l[li], lat_inhibitory, True, gen)
                self.lat_mods.append(
                    FlyModulator(self.d_lat[li], w_l[li], lat_kinds, b0=b0, free=free_mode)
                )

            for li in range(core_layers - 1):
                if stateless:
                    # Stateless control reads current-layer local drive, no top-down memory
                    self.fb_cells.append(JacobiFeedback(w_l[li], self.d_fb[li], top_ch=None))
                else:
                    top_ch = w_l[-1] if li < core_layers - 2 else None
                    self.fb_cells.append(JacobiFeedback(w_l[li + 1], self.d_fb[li], top_ch=top_ch))
                fb_kinds = None if free_mode else fixed_kinds(w_l[li], fb_inhibitory, True, gen)
                self.fb_mods.append(
                    FlyModulator(self.d_fb[li], w_l[li], fb_kinds, b0=b0, free=free_mode)
                )

        # Runtime hooks for causal ablations and XAI probe recording (inactive during training)
        self.ablate_fb: str | None = None
        self.ablate_lat: str | None = None
        self.trace: dict | None = None

        self.realization = {
            "widths": self.widths,
            "d_lat": self.d_lat if recurrent else [],
            "d_fb": self.d_fb if recurrent else [],
            "lat_fb_ratio": list(lat_fb_ratio),
            "fb_inhibitory": fb_inhibitory,
            "lat_inhibitory": lat_inhibitory,
            "gates": gates,
            "stateless": stateless,
            "recurrent": recurrent,
            "lat_counts": [m.counts() for m in self.lat_mods] if self.lat_mods else None,
            "fb_counts": [m.counts() for m in self.fb_mods] if self.fb_mods else None,
        }

    def _run_step(
        self,
        e_t: torch.Tensor,
        t: int,
        h_prev: list[torch.Tensor] | None,
        r_prev: list[torch.Tensor | None] | None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
        _set_step(self.L_ff, t)
        h_cur: list[torch.Tensor] = []
        r_cur: list[torch.Tensor | None] = []

        for li in range(self.core_layers):
            inp = e_t if li == 0 else h_cur[li - 1]
            h_tilde, shortcut = self.L_ff[li].forward_ff(inp)
            y = h_tilde
            lat_delta = torch.zeros_like(h_tilde)
            fb_delta = torch.zeros_like(h_tilde)

            if self.recurrent and self.gates_mode != "none" and t > 0:
                if self.stateless:
                    # Reads current instantaneous drive h_tilde only (no memory or top-down)
                    r_l, g_l = self.lat_cells[li](h_tilde, None)
                    y, lat_delta = self.lat_mods[li](y, r_l, ablate=self.ablate_lat)
                    r_cur.append(None)
                    if li < self.core_layers - 1:
                        f_l = self.fb_cells[li](h_tilde, h_tilde.shape[-2:])
                        y, fb_delta = self.fb_mods[li](y, f_l, ablate=self.ablate_fb)
                elif h_prev is not None and r_prev is not None:
                    r_l, g_l = self.lat_cells[li](h_prev[li], r_prev[li])
                    y, lat_delta = self.lat_mods[li](y, r_l, ablate=self.ablate_lat)
                    r_cur.append(r_l)
                    if li < self.core_layers - 1:
                        top = h_prev[-1] if li < self.core_layers - 2 else None
                        f_l = self.fb_cells[li](h_prev[li + 1], h_tilde.shape[-2:], top=top)
                        y, fb_delta = self.fb_mods[li](y, f_l, ablate=self.ablate_fb)
                else:
                    r_cur.append(None)
            else:
                r_cur.append(None)

            h_l = self.L_ff[li].finish(y, shortcut)
            h_cur.append(h_l)

            if self.trace is not None:
                self.trace.setdefault("ff_norm", []).append(
                    (t, li, h_tilde.detach().float().pow(2).mean().sqrt().item())
                )
                self.trace.setdefault("lat_delta", []).append(
                    (t, li, lat_delta.detach().float().pow(2).mean().sqrt().item())
                )
                self.trace.setdefault("fb_delta", []).append(
                    (t, li, fb_delta.detach().float().pow(2).mean().sqrt().item())
                )
                self.trace.setdefault("h_states", {}).setdefault((t, li), h_l.detach())
                if r_cur[-1] is not None:
                    self.trace.setdefault("r_states", {}).setdefault((t, li), r_cur[-1].detach())

        return h_cur, r_cur

    def forward_all_steps(
        self,
        x: torch.Tensor,
        steps: int | None = None,
    ) -> torch.Tensor:
        """Return logits for every step: shape (T, B, num_classes).

        Supports static x (B, C, H, W) and sequential x (B, T, C, H, W).
        """
        seq_input = x.dim() == 5
        T = x.shape[1] if seq_input else (steps or self.timesteps)
        if not self.recurrent:
            T = 1

        e_static = None if seq_input else self.E(x)
        h_prev: list[torch.Tensor] | None = None
        r_prev: list[torch.Tensor | None] | None = None
        step_logits = []

        for t in range(T):
            e_t = self.E(x[:, t]) if seq_input else e_static
            h_prev, r_prev = self._run_step(e_t, t, h_prev, r_prev)
            step_logits.append(self.head(self.D(h_prev[-1])))

        return torch.stack(step_logits, dim=0)

    def forward(self, x: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """In training: returns (T_batch, B, C) for anytime / sequential loss.
        In eval: unrolls L for T steps and runs late readout D once on h^K_T -> (B, C)."""
        seq_input = x.dim() == 5
        if self.training:
            if not seq_input and self.recurrent and self.anytime_train and steps is None:
                # Run full unroll so t=1..T anytime loss and StepBatchNorm train on every batch
                t_batch = self.timesteps
            else:
                t_batch = x.shape[1] if seq_input else (steps or self.timesteps)
            return self.forward_all_steps(x, steps=t_batch)

        T = x.shape[1] if seq_input else (steps or self.timesteps)
        if not self.recurrent:
            T = 1
        e_static = None if seq_input else self.E(x)
        h_prev: list[torch.Tensor] | None = None
        r_prev: list[torch.Tensor | None] | None = None
        for t in range(T):
            e_t = self.E(x[:, t]) if seq_input else e_static
            h_prev, r_prev = self._run_step(e_t, t, h_prev, r_prev)
        assert h_prev is not None
        return self.head(self.D(h_prev[-1]))

    def mech_telemetry(self) -> dict[str, float]:
        """Scalar mechanistic diagnostics for tracker logging every 5 epochs."""
        out: dict[str, float] = {}
        if self.lat_mods:
            out["mech/lat_gain"] = sum(
                m.proj.weight.detach().abs().mean().item() for m in self.lat_mods
            ) / len(self.lat_mods)
        if self.fb_mods:
            inh_vals, exc_vals = [], []
            for m in self.fb_mods:
                w = m.proj.weight.detach().abs().mean(dim=(1, 2, 3))
                if m.free:
                    eff_sign = m.beta.detach().view(-1) * m.proj.weight.detach().sum(dim=(1, 2, 3))
                    neg = eff_sign < 0
                    pos = eff_sign > 0
                    inh_vals.append(w[neg].mean().item() if neg.any() else 0.0)
                    exc_vals.append(w[pos].mean().item() if pos.any() else 0.0)
                else:
                    inh_mask = (m.kinds == SUB) | (m.kinds == DIV)
                    exc_mask = m.kinds == ADD
                    if inh_mask.any():
                        inh_vals.append(w[inh_mask].mean().item())
                    if exc_mask.any():
                        exc_vals.append(w[exc_mask].mean().item())
            if inh_vals:
                out["mech/fb_inh_gain"] = sum(inh_vals) / len(inh_vals)
            if exc_vals:
                out["mech/fb_exc_gain"] = sum(exc_vals) / len(exc_vals)
        if self.gates_mode == "free" and self.fb_mods:
            inh_fracs = []
            for m in self.fb_mods:
                eff_sign = m.beta.detach().view(-1) * m.proj.weight.detach().sum(dim=(1, 2, 3))
                active = eff_sign != 0
                if active.any():
                    inh_fracs.append((eff_sign[active] < 0).float().mean().item())
                else:
                    inh_fracs.append(0.5)
            out["mech/free_fb_inh_frac"] = sum(inh_fracs) / len(inh_fracs)
        return out
