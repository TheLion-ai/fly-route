"""Principle C v3: SwitchboardC (pure routes + retinotopic gated opponency + Stage 3 bottleneck).

Implements SPEC_v3.md Section 2.3 and Section 4.1:
- Works on both 13-band m-eurosat and 12-band m-bigearthnet Sentinel-2 inputs.
- C-fly:
  - Stage 1: 5 disjoint pure convolutional towers at full resolution HxW.
  - visible splits after Stage 1 into 2 pure private branches (`lowpass` and `contrast`), with
    no raw shared leak into mixed towers (`share_branch=False`).
  - coastal_atmos runs as the 2nd pure sensor route (lowest inter-group correlation, 4a1c02e).
  - Stage 2: remaining 3 land groups (`red_edge`, `nir`, `swir`) mix in pairs via retinotopic
    gated opponency:
      m_ij = GroupNorm(W_opp [s_i, s_j, s_i - s_j])
      h_in_ij = Proj(s_i + s_j) + gamma_ij * tanh(m_ij),   gamma_ij init = 0.1
  - Stage 3: normalized Switchboard Bottleneck (BOTTLENECK=4) exchanged ONLY among mixed towers
    with learned GAP reception gates; pure routes stay 100% independent until linear readout.
- Controls:
  - C-dense-early: single pyramid mixing all bands from layer 1.
  - C-dense-late: 5 independent towers fused only in the final linear classifier after GAP.
  - C-null: identical sparse topology as C-fly with randomly permuted physical band group roles.
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import nn

from flyprior.models.backbone import stage, stage_widths
from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.principle_c import BOTTLENECK, GROUP_NAMES
from flyprior.models.principle_c2 import OPS


def _gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(ch, 8) or 1, ch)


class RetinotopicOpponency(nn.Module):
    """Pixelwise spectral opponency + normalized additive fallback (gamma_ij init=0.1)."""

    def __init__(self, in_ch: int, out_ch: int, gamma_init: float = 0.1):
        super().__init__()
        self.proj_sum = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.sum_norm = _gn(out_ch)
        self.w_opp = nn.Conv2d(3 * in_ch, out_ch, 1, bias=False)
        self.gn = _gn(out_ch)
        self.gamma = nn.Parameter(torch.full((1, out_ch, 1, 1), gamma_init))

    def forward(self, si: torch.Tensor, sj: torch.Tensor) -> torch.Tensor:
        m = self.gn(self.w_opp(torch.cat([si, sj, si - sj], dim=1)))
        return self.sum_norm(self.proj_sum(si + sj)) + self.gamma.to(m.dtype) * torch.tanh(m)


class SwitchboardC(nn.Module):
    """C-fly and C-null for 12-band and 13-band multispectral inputs."""

    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int = 20,
        blocks_per_stage: int = 1,
        bands: dict[str, list[int]],
        branch_group: str = "visible",
        pure_sensor: str = "coastal_atmos",
        random_roles: bool = False,
        share_branch: bool = False,
        depth: int = 2,
        width_ratio: float = 2.0,
        gamma_init: float = 0.1,
    ):
        super().__init__()
        if random_roles:
            perm = torch.randperm(len(GROUP_NAMES), generator=gen, device="cpu").tolist()
            roles = [GROUP_NAMES[i] for i in perm]
            # Reject physical {branch_group, pure_sensor} pair regardless of order
            if {roles[0], roles[1]} == {branch_group, pure_sensor}:
                roles[1], roles[2] = roles[2], roles[1]
            branch_group, pure_sensor = roles[0], roles[1]

        w1, w2, w3 = stage_widths(base_width, width_ratio)
        self.widths = [w1, w2, w3]
        self.share_branch = share_branch
        self.band_idx = [bands[g] for g in GROUP_NAMES]
        self.branch_idx = GROUP_NAMES.index(branch_group)
        self.sensor_idx = GROUP_NAMES.index(pure_sensor)
        rest = [i for i in range(5) if i not in (self.branch_idx, self.sensor_idx)]
        self.mixed_pairs = list(itertools.combinations(rest, 2))

        # Split branch group's full stage-1 output into pure private branches (lowpass, contrast)
        n_splits = 3 if share_branch else 2
        cuts = [round(k * w1 / n_splits) for k in range(n_splits + 1)]
        self.slices = [slice(a, b) for a, b in zip(cuts, cuts[1:])]
        self.branch_ops = ["lowpass", "contrast"] + (["identity"] if share_branch else [])
        vis_shared_ch = (self.slices[2].stop - self.slices[2].start) if share_branch else 0

        # Stage 1: 5 disjoint pure towers at full resolution
        self.stage1_stem = nn.ModuleList([conv_bn(len(b), w1) for b in self.band_idx])
        self.stage1 = nn.ModuleList(
            [stage(w1, w1, 1, blocks_per_stage, depth) for _ in self.band_idx]
        )

        # Stage 2:
        # Routes order: [pure_sensor, branch_lowpass, branch_contrast, mixed_0, mixed_1, mixed_2]
        self.opponency = nn.ModuleList(
            [RetinotopicOpponency(w1, w1, gamma_init=gamma_init) for _ in self.mixed_pairs]
        )
        pure_in_chs = [
            w1,
            self.slices[0].stop - self.slices[0].start,
            self.slices[1].stop - self.slices[1].start,
        ]
        mixed_in_chs = [w1 + vis_shared_ch for _ in self.mixed_pairs]
        self.mixed = [False, False, False] + [True] * len(self.mixed_pairs)

        self.stage2 = nn.ModuleList(
            [stage(c, w2, 2, blocks_per_stage, depth) for c in pure_in_chs + mixed_in_chs]
        )
        self.transition = nn.ModuleList([ConvBlock(w2, w3, 2, depth) for _ in self.mixed])

        # Stage 3: normalized switchboard bottleneck (4 ch) + scaled msg + GAP recv gate
        self.stage3 = nn.ModuleList()
        self.proj = nn.ModuleList()
        self.msg_norm = nn.ModuleList()
        self.alpha_msg = nn.ParameterList()
        self.recv_gate = nn.ModuleList()
        n_mixed = sum(self.mixed)

        for _ in range(blocks_per_stage):
            self.stage3.append(
                nn.ModuleList(
                    [ConvBlock(w3 + BOTTLENECK if m else w3, w3, 1, depth) for m in self.mixed]
                )
            )
            self.proj.append(
                nn.ModuleList(
                    [
                        nn.Conv2d(w3, BOTTLENECK, 1, bias=False) if m else nn.Identity()
                        for m in self.mixed
                    ]
                )
            )
            self.msg_norm.append(_gn(BOTTLENECK))
            self.alpha_msg.append(nn.Parameter(torch.full((1, BOTTLENECK, 1, 1), 0.25)))
            gates = nn.ModuleList([nn.Linear(w3, BOTTLENECK) for _ in range(n_mixed)])
            for g in gates:
                nn.init.zeros_(g.weight)
                nn.init.constant_(g.bias, 1.0)
            self.recv_gate.append(gates)

        self.fc = nn.Linear(len(self.mixed) * w3, num_classes)
        self.trace: dict | None = None
        self.realization = {
            "branch_group": branch_group,
            "pure_sensor": pure_sensor,
            "share_branch": share_branch,
            "mixed_pairs": [[GROUP_NAMES[i], GROUP_NAMES[j]] for i, j in self.mixed_pairs],
            "widths": self.widths,
        }

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        stems = [stem(x[:, idx]) for stem, idx in zip(self.stage1_stem, self.band_idx)]
        s1 = [blk(st) for blk, st in zip(self.stage1, stems)]
        # Apply lowpass (luminance) and local contrast after the full pure Stage 1 tower
        b_out = s1[self.branch_idx]
        b_lp = OPS["lowpass"](b_out[:, self.slices[0]]).to(b_out.dtype)
        b_ct = OPS["contrast"](b_out[:, self.slices[1]]).to(b_out.dtype)

        s2_inputs = [s1[self.sensor_idx], b_lp, b_ct]
        for opp, (i, j) in zip(self.opponency, self.mixed_pairs):
            h_ij = opp(s1[i], s1[j])
            if self.share_branch:
                s2_inputs.append(torch.cat([h_ij, b_out[:, self.slices[2]]], dim=1))
            else:
                s2_inputs.append(h_ij)

        h = [blk(inp) for blk, inp in zip(self.stage2, s2_inputs)]
        h = [tr(y) for tr, y in zip(self.transition, h)]

        first_m = self.mixed.index(True)
        for _n, (blocks, projs, norm, alpha, gates) in enumerate(
            zip(self.stage3, self.proj, self.msg_norm, self.alpha_msg, self.recv_gate)
        ):
            z = alpha.to(h[first_m].dtype) * norm(
                sum(p(t) for p, t, m in zip(projs, h, self.mixed) if m)
            )
            zs: list[torch.Tensor | None] = [None] * len(self.mixed)
            for j, lin in enumerate(gates):
                g = torch.sigmoid(lin(h[first_m + j].mean(dim=(2, 3)).float())).to(z.dtype)
                zs[first_m + j] = z * g[:, :, None, None]

            if self.trace is not None:
                z_rms = z.detach().float().pow(2).mean().sqrt().item()
                h_rms = (
                    torch.stack([t.detach().float().pow(2).mean().sqrt() for t in h[first_m:]])
                    .mean()
                    .item()
                )
                self.trace.setdefault("z_to_h_rms", []).append(z_rms / max(h_rms, 1e-8))

            h = [
                b(t) if zk is None else b(torch.cat([t, zk], dim=1))
                for b, t, zk in zip(blocks, h, zs)
            ]
        return [t.mean(dim=(2, 3)) for t in h]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.cat(self.features(x), dim=1))

    def mech_telemetry(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.opponency:
            out["mech/opp_gamma"] = sum(
                o.gamma.detach().abs().mean().item() for o in self.opponency
            ) / len(self.opponency)
        return out


class DenseEarlyV3(nn.Module):
    """C-dense-early: single pyramid mixing all bands from layer 1, with per-stage block counts."""

    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int = 44,
        blocks_per_stage: int = 1,
        stage_blocks: list[int] | None = None,
        depth: int = 2,
        width_ratio: float = 2.0,
    ):
        super().__init__()
        widths = stage_widths(base_width, width_ratio, 3)
        sb = list(stage_blocks or [blocks_per_stage] * 3)
        self.stem = conv_bn(in_ch, widths[0])
        self.stages = nn.ModuleList(
            [
                stage(widths[max(i - 1, 0)], widths[i], 1 if i == 0 else 2, sb[i], depth)
                for i in range(3)
            ]
        )
        self.fc = nn.Linear(widths[-1], num_classes)
        self.realization = {"widths": widths, "stage_blocks": sb}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for st in self.stages:
            h = st(h)
        return self.fc(h.mean(dim=(2, 3)))


class DenseLateV3(nn.Module):
    """C-dense-late for 12-band or 13-band inputs: 5 independent towers fused at linear head."""

    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int = 20,
        blocks_per_stage: int = 1,
        stage_blocks: list[int] | None = None,
        bands: dict[str, list[int]],
        depth: int = 2,
        width_ratio: float = 2.0,
    ):
        super().__init__()
        widths = stage_widths(base_width, width_ratio)
        sb = list(stage_blocks or [blocks_per_stage] * 3)
        self.band_idx = [bands[g] for g in GROUP_NAMES]
        self.towers = nn.ModuleList(
            [
                nn.Sequential(
                    conv_bn(len(b), widths[0]),
                    *[
                        stage(widths[max(i - 1, 0)], widths[i], 1 if i == 0 else 2, sb[i], depth)
                        for i in range(3)
                    ],
                )
                for b in self.band_idx
            ]
        )
        self.fc = nn.Linear(5 * widths[2], num_classes)
        self.realization = {"widths": widths, "stage_blocks": sb}

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [t(x[:, idx]).mean(dim=(2, 3)) for t, idx in zip(self.towers, self.band_idx)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.cat(self.features(x), dim=1))
