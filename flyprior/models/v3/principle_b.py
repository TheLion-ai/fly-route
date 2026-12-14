"""Principle B v3: GradualMultiResB + symmetrical FPN-1x1 multi-scale head (SPEC_v3.md Section 2.2).

Arms (all share the symmetrical `seg_all=True` FPN-1x1 multi-scale readout for segmentation):
- B-fly: gradual scale opening (stem=1x -> Stage1:{1,1/2} -> Stage2:{1,1/2,1/4} -> Stage3:{1..1/8}),
  abundance law widths [C, rC, r^2 C, r^3 C] (default r=2.0 -> N_g halves per octave),
  biological pool_down + adjacent-octave exchange (`neighbours=True`).
- B-pyramid: single-path ResNet pyramid 1 -> 1/2 -> 1/4 -> 1/8 with the same FPN-1x1 seg_all head.
- B-uniform: gradual multi-res with constant widths [C_u, C_u, C_u, C_u].
- B-anti-fly: gradual multi-res with inverted widths [8C_a, 4C_a, 2C_a, C_a], matched in BOTH
  Params and FLOPs via `(base_width, group_blocks)`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from flyprior.models.backbone import stage_widths
from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.principle_b import N_GROUPS, Exchange


class SymFPNSegHead(nn.Module):
    """Unified symmetrical FPN-1x1 + 2-layer SegHead reading all 4 resolution groups."""

    def __init__(self, widths: list[int], num_classes: int, head_dim: int = 32):
        super().__init__()
        self.projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(w, head_dim, 1, bias=False),
                    nn.BatchNorm2d(head_dim),
                    nn.ReLU(inplace=True),
                )
                for w in widths
            ]
        )
        in_ch = len(widths) * head_dim
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, head_dim, 3, 1, 1, bias=False),
            nn.BatchNorm2d(head_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_dim, num_classes, 1),
        )

    def forward(self, maps: list[torch.Tensor], target_hw: tuple[int, int]) -> torch.Tensor:
        size = maps[0].shape[-2:]
        aligned = []
        for proj, m in zip(self.projs, maps):
            p = proj(m)
            if p.shape[-2:] != size:
                p = F.interpolate(p, size=size, mode="bilinear", align_corners=False)
            aligned.append(p)
        out = self.fuse(torch.cat(aligned, dim=1))
        if out.shape[-2:] != target_hw:
            out = F.interpolate(out, size=target_hw, mode="bilinear", align_corners=False)
        return out


class GradualMultiResB(nn.Module):
    """Gradual Multi-Resolution Network (B-fly, B-uniform, B-anti-fly) and B-pyramid."""

    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int = 12,
        blocks_per_stage: int = 1,
        variant: str = "fly",
        width_ratio: float = 2.0,
        group_blocks: list[int] | None = None,
        stage_blocks: tuple[int, ...] | list[int] | None = None,
        post_refine: bool = True,
        depth: int = 2,
        head_dim: int = 32,
        fine_gate: str = "none",
    ):
        super().__init__()
        assert variant in ("fly", "pyramid", "uniform", "anti_fly"), variant
        self.variant = variant
        self.head_dim = head_dim
        self.post_refine = post_refine
        if variant == "pyramid" and fine_gate != "none":
            raise ValueError("A fine-scale gate requires inter-scale exchange")

        if variant == "uniform":
            w = [base_width] * N_GROUPS
        elif variant == "anti_fly":
            w = list(reversed(stage_widths(base_width, width_ratio, N_GROUPS)))
        else:
            w = stage_widths(base_width, width_ratio, N_GROUPS)

        self.widths = w
        gb = list(group_blocks or [1] * N_GROUPS)
        assert len(gb) == N_GROUPS
        sb = [max(1, blocks_per_stage * int(r)) for r in (stage_blocks or (1, 1, 2))]
        assert len(sb) == 3

        self.stem = conv_bn(in_ch, w[0])

        if variant == "pyramid":
            # Single-path 4-scale pyramid: Stage 0..3 (1x, 1/2x, 1/4x, 1/8x)
            self.pyr_stages = nn.ModuleList(
                [
                    nn.Sequential(
                        *[
                            ConvBlock(
                                w[g - 1] if (g > 0 and b == 0) else w[g],
                                w[g],
                                2 if (g > 0 and b == 0) else 1,
                                depth,
                            )
                            for b in range(max(1, blocks_per_stage * gb[g]))
                        ]
                    )
                    for g in range(N_GROUPS)
                ]
            )
            self.down = None
            self.stages = None
            self.post = None
            self.final = None
        else:
            # Gradual multi-res: stem=1x, Stage1={1,1/2}, Stage2={1..1/4}, Stage3={1..1/8}
            self.pyr_stages = None
            self.down = nn.ModuleList([conv_bn(w[g - 1], w[g], 2) for g in range(1, N_GROUPS)])
            self.stages = nn.ModuleList()
            for s in range(3):
                n = s + 2
                reps = nn.ModuleList()
                for _ in range(sb[s]):
                    reps.append(
                        nn.ModuleList(
                            [
                                nn.ModuleList(
                                    [
                                        nn.Sequential(
                                            *[ConvBlock(c, c, 1, depth) for _ in range(k)]
                                        )
                                        for c, k in zip(w[:n], gb[:n])
                                    ]
                                ),
                                Exchange(
                                    w[:n], neighbours=True, pool_down=True, fine_gate=fine_gate
                                ),
                            ]
                        )
                    )
                self.stages.append(reps)
            if post_refine:
                self.post = nn.ModuleList([ConvBlock(c, c, 1, depth) for c in w])
                self.final = None
            else:
                self.post = None
                self.final = Exchange(w, neighbours=True, pool_down=True, fine_gate=fine_gate)

        self.fc = nn.Linear(sum(w), num_classes)
        self.realization = {
            "variant": variant,
            "widths": w,
            "width_ratio": width_ratio,
            "group_blocks": gb,
            "stage_blocks": sb if variant != "pyramid" else None,
            "post_refine": post_refine if variant != "pyramid" else False,
            "head_dim": head_dim,
            "gradual": variant != "pyramid",
            "pool_down": variant != "pyramid",
            "neighbours": variant != "pyramid",
            "seg_all": True,
        }
        if fine_gate != "none":
            self.realization["fine_gate"] = fine_gate

    def groups(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.variant == "pyramid":
            h = self.stem(x)
            out = []
            for st in self.pyr_stages:
                h = st(h)
                out.append(h)
            return out

        xs = [self.stem(x)]
        xs.append(self.down[0](xs[-1]))
        for reps in self.stages:
            for blocks, exchange in reps:
                xs = exchange([b(t) for b, t in zip(blocks, xs)])
            if len(xs) < N_GROUPS:
                xs.append(self.down[len(xs) - 1](xs[-1]))
        if self.post is not None:
            return [p(t) for p, t in zip(self.post, xs)]
        return self.final(xs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.cat([g.mean(dim=(2, 3)) for g in self.groups(x)], dim=1))

    def unit_counts(self, input_hw: int = 64) -> dict[tuple[int, int], int]:
        if self.variant == "pyramid":
            return {(g + 1, g): self.widths[g] * (input_hw // 2**g) ** 2 for g in range(N_GROUPS)}
        return {
            (s, g): self.widths[g] * (input_hw // 2**g) ** 2
            for s in (1, 2, 3)
            for g in range(s + 1)
        }


class SegModelV3(nn.Module):
    """Segmentation wrapper attaching SymFPNSegHead (seg_all=True) to any B-v3 backbone."""

    def __init__(self, backbone: GradualMultiResB, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = SymFPNSegHead(backbone.widths, num_classes, head_dim=backbone.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone.groups(x), x.shape[-2:])
